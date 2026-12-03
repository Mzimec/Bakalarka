"""Start a local XMage CPU duel and pilot it with the native Cards engine."""

import argparse
from contextlib import contextmanager, ExitStack, closing
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as xml

from xmage_duel import load_deck


TOOLS = Path(__file__).resolve().parent


def local_ports(count):
    with ExitStack() as stack:
        sockets = [stack.enter_context(closing(socket.socket())) for _ in range(count)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]


def build_paths(root, name):
    target = root / name / "target"
    (jar,) = target.glob(f"{'mage-server-*' if name == 'Mage.Server' else 'mage-client-bridge'}.jar")
    dependencies = (target / "cards-classpath.txt").read_text(encoding="utf-8").strip().split(os.pathsep)
    if not dependencies or not all(Path(path).is_file() for path in dependencies):
        raise ValueError(f"{name} classpath is incomplete.")
    return os.pathsep.join((str(jar), *dependencies)), dependencies


def configure_server(root, output, dependencies, port, secondary):
    config = xml.parse(root / "Mage.Server/config/config.xml")
    config.find("server").attrib.update(serverAddress="127.0.0.1", port=str(port), secondaryBindPort=str(secondary),
                                        authenticationActivated="false")
    plugins = output / "plugins"
    plugins.mkdir()
    copied = set()
    for node in config.iter():
        jar = node.get("jar")
        if not jar or jar in copied:
            continue
        prefix = Path(jar).stem + "-"
        source = next((Path(p) for p in dependencies if Path(p).name.startswith(prefix)), None)
        if source:
            shutil.copyfile(source, plugins / jar)
            copied.add(jar)
    file = output / "server.xml"
    config.write(file, encoding="utf-8", xml_declaration=True)
    return file


def mcts_classpath(root, output, javac, classpath):
    source = (root / "Mage/src/main/java/mage/game/GameImpl.java").read_text(encoding="utf-8")
    guard = ("public void checkConcede(boolean mustRunInGameThread) {\n"
             "        // must run in game thread all the time\n"
             "        if (mustRunInGameThread) {")
    if source.count(guard) != 1:
        raise ValueError("The XMage source does not match the MCTS worker compatibility patch.")
    # Each simulated game owns its concede queue. Live games retain the game-thread check.
    patched = guard.replace("if (mustRunInGameThread)", "if (mustRunInGameThread && !isSimulation())")
    local_source = output / "GameImpl.java"
    local_source.write_text(source.replace(guard, patched), encoding="utf-8")
    overlay = output / "classes"
    overlay.mkdir()
    with (output / "mcts-build.log").open("x", encoding="utf-8") as log:
        result = subprocess.run([str(javac), "--release", "21", "-encoding", "UTF-8", "-cp", classpath,
                                 "-d", str(overlay), str(local_source)], stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Could not compile the MCTS compatibility patch. See {log.name}.")
    log_config = (root / "Mage.Server/src/main/resources/log4j.properties").read_text(encoding="utf-8")
    (overlay / "log4j.properties").write_text(
        log_config + "\nlog4j.logger.mage.player.ai.ComputerPlayerMCTS=info\n", encoding="utf-8")
    return os.pathsep.join((str(overlay), classpath))


def mcts_work(path):
    simulations = 0
    with path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if "FATAL" in line and ("ComputerPlayerMCTS" in line or "AI-SIM-MCTS" in line):
                raise RuntimeError(f"XMage MCTS reported a fatal error. See {path}.")
            match = re.search(r"Player: XMageCPU Simulated (\d+) games", line)
            if match:
                simulations += int(match[1])
    if simulations == 0:
        raise RuntimeError("XMage MCTS recorded no completed simulations.")
    return simulations


@contextmanager
def java_process(command, directory, logfile):
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with logfile.open("x", encoding="utf-8") as log, subprocess.Popen(
            command, cwd=directory, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
            creationflags=flags) as process:
        try:
            yield process
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


def wait_ready(port, process, logfile):
    until = time.monotonic() + 120
    while time.monotonic() < until and process.poll() is None:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=.5):
                return
        except OSError:
            time.sleep(.2)
    raise RuntimeError(f"Local process failed to open port {port}. See {logfile}.")


def server_result(path):
    # The server may finish writing the authoritative outcome just after the client observes game over.
    until = time.monotonic() + 5
    while time.monotonic() < until:
        if path.is_file():
            with path.open(encoding="utf-8") as events:
                for line in events:
                    if not line.endswith("\n"):
                        break
                    event = json.loads(line)
                    if event["type"] == "game_end":
                        return {"winner": event["winner"], "life": event["life_totals"],
                                "turn": (event.get("state") or {}).get("turn")}
        time.sleep(.1)
    raise RuntimeError("XMage did not record an authoritative game result.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xmage", type=Path, required=True, help="built mage-bench checkout")
    parser.add_argument("--java", default="java", help="Java 21+ executable")
    parser.add_argument("--decks", type=Path, nargs=2, required=True, metavar=("OURS", "OPPONENT"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", choices=("cards", "cpu"), default="cards", help="winner of the opening die roll")
    parser.add_argument("--opponent", choices=("mad", "mcts"), default="mad", help="XMage server-controlled AI")
    parser.add_argument("--opponent-skill", type=int, default=1, help="XMage skill setting for the CPU seat")
    parser.add_argument("--server-cpus", type=int, help="logical CPUs visible to the XMage JVM")
    parser.add_argument("--search-args", nargs=argparse.REMAINDER, default=[], help="pass search options last")
    args = parser.parse_args()
    if (not 1 <= args.opponent_skill <= (2**31 - 1) // 2
            or (args.server_cpus is not None and not 1 <= args.server_cpus < 2**31)):
        parser.error("opponent skill and server CPU count must be positive Java integers")
    try:
        root = args.xmage.resolve(strict=True)
        java = shutil.which(args.java)
        if not java:
            raise ValueError(f"Java executable not found: {args.java}")
        decks = [path.resolve(strict=True) for path in args.decks]
        for deck in decks:
            load_deck(deck)
        sets = sorted({match for deck in decks for match in
                       re.findall(r"\[([^:\]]+):[^\]]+\]", deck.read_text(encoding="utf-8-sig"))})
        if not sets:
            raise ValueError("Use XMage decks with explicit set codes and collector numbers.")
        server_cp, dependencies = build_paths(root, "Mage.Server")
        bridge_cp, _ = build_paths(root, "Mage.Client.Bridge")
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        if args.opponent == "mcts":
            javac = Path(java).with_name("javac.exe" if os.name == "nt" else "javac")
            server_cp = mcts_classpath(root, output, javac, server_cp)
        server_port, secondary, bridge_port = local_ports(3)
        config = configure_server(root, output, dependencies, server_port, secondary)
        opens = "--add-opens=java.base/java.io=ALL-UNNAMED"
        cpu_option = [f"-XX:ActiveProcessorCount={args.server_cpus}"] if args.server_cpus else []
        server = [java, "-Xmx1024m", opens, *cpu_option, f"-Dxmage.config.path={config}",
                  f"-Dxmage.sets.allowed={','.join(sets)}", "-cp", server_cp, "mage.server.Main"]
        host = [java, "-Xmx512m", opens, "-cp", bridge_cp, str(TOOLS / "xmage/HostDuel.java"),
                str(server_port), str(bridge_port), *map(str, decks), args.start, args.opponent, str(args.opponent_skill)]
        with ExitStack() as processes:
            server_log, host_log = output / "server.log", output / "bridge.log"
            server_process = processes.enter_context(java_process(server, output, server_log))
            wait_ready(server_port, server_process, server_log)
            host_process = processes.enter_context(java_process(host, output, host_log))
            wait_ready(bridge_port, host_process, host_log)
            command = [sys.executable, "-B", str(TOOLS / "xmage_duel.py"), "--bridge-port", str(bridge_port),
                       "--decks", *map(str, decks), "--log", str(output / "decisions.jsonl"), *args.search_args]
            result = subprocess.run(command, stdout=subprocess.PIPE, text=True, encoding="utf-8")
            if result.returncode:
                print(result.stdout.strip())
                return result.returncode
            report = json.loads(result.stdout)
            report.update(server_result(output / "server_game_events.jsonl"))
            report.update(opponent="COMPUTER_MONTE_CARLO" if args.opponent == "mcts" else "COMPUTER_MAD",
                          opponent_skill=args.opponent_skill, server_cpus=args.server_cpus)
            if args.opponent == "mcts":
                report.update(opponent_simulations=mcts_work(server_log), opponent_patch="allow-simulation-concede-queue")
            formatted = json.dumps(report, indent=2)
            (output / "result.json").write_text(formatted + "\n", encoding="utf-8")
            print(formatted)
            return 0
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Could not run XMage: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
