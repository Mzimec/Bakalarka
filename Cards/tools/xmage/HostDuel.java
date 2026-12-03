import mage.cards.repository.CardScanner;
import mage.client.bridge.BridgeClient;
import mage.client.bridge.BridgeMageClient;
import mage.client.bridge.McpServer;
import mage.constants.MatchBufferTime;
import mage.constants.MatchTimeLimit;
import mage.constants.MultiplayerAttackOption;
import mage.constants.RangeOfInfluence;
import mage.constants.SkillLevel;
import mage.game.match.MatchOptions;
import mage.players.PlayerType;
import mage.players.net.UserData;
import mage.players.net.UserGroup;
import mage.players.net.UserSkipPrioritySteps;
import mage.remote.Connection;
import mage.remote.SessionImpl;

/** Create one headless local duel using the public mage-bench client API. */
public class HostDuel {
    public static void main(String[] args) throws Exception {
        if (args.length != 7) {
            throw new IllegalArgumentException("Expected server-port bridge-port our.dck opponent.dck cards|cpu mad|mcts skill");
        }
        PlayerType opponent = switch (args[5]) {
            case "mad" -> PlayerType.COMPUTER_MAD;
            case "mcts" -> PlayerType.COMPUTER_MONTE_CARLO;
            default -> throw new IllegalArgumentException("Unsupported XMage opponent: " + args[5]);
        };
        int skill = Integer.parseInt(args[6]);
        String ourName = "CardsAgent", cpuName = "XMageCPU";
        String chooser = switch (args[4]) {
            case "cards" -> ourName;
            case "cpu" -> cpuName;
            default -> throw new IllegalArgumentException("The starting player must be cards or cpu.");
        };
        CardScanner.scanned = true;
        var ours = BridgeClient.loadDeck(args[2]);
        var theirs = BridgeClient.loadDeck(args[3]);
        var client = new BridgeMageClient(ourName);
        var session = new SessionImpl(client);
        client.setSession(session);
        client.getCallbackHandler().setDeckList(ours);

        var connection = new Connection();
        connection.setHost("127.0.0.1");
        connection.setPort(Integer.parseInt(args[0]));
        connection.setUsername(ourName);
        connection.setPassword("");
        connection.setProxyType(Connection.ProxyType.NONE);
        connection.setUserData(new UserData(UserGroup.PLAYER, 0, false, false,
            new UserSkipPrioritySteps(), "world", false, true, true, false, false, true, 1, true, false, ""));

        var mcp = new McpServer(client);
        try {
            if (!session.connectStart(connection)) {
                throw new IllegalStateException("Cannot connect to XMage: " + session.getLastError());
            }
            var options = new MatchOptions("Cards vs XMage", "Two Player Duel", false);
            options.getPlayerTypes().add(PlayerType.HUMAN);
            options.getPlayerTypes().add(opponent);
            options.setDeckType("Constructed - Freeform Unlimited");
            options.setChoosingPlayerName(chooser);
            options.setRange(RangeOfInfluence.ALL);
            options.setAttackOption(MultiplayerAttackOption.MULTIPLE);
            options.setMatchTimeLimit(MatchTimeLimit.NONE);
            options.setMatchBufferTime(MatchBufferTime.NONE);
            options.setSkillLevel(SkillLevel.CASUAL);
            options.setQuitRatio(100);
            options.setWinsNeeded(1);
            options.setGameLogDir(System.getProperty("user.dir"));
            var room = session.getMainRoomId();
            var table = session.createTable(room, options);
            if (table == null || !session.joinTable(room, table.getTableId(), ourName, PlayerType.HUMAN, 1, ours, "")
                    || !session.joinTable(room, table.getTableId(), cpuName, opponent, skill, theirs, "")
                    || !session.startMatch(room, table.getTableId())) {
                throw new IllegalStateException("Could not start Cards vs XMage.");
            }
            Thread.ofVirtual().start(() -> mcp.start(Integer.parseInt(args[1])));
            Thread.ofVirtual().start(() -> {
                try {
                    while (true) {
                        Thread.sleep(20_000);
                        session.ping();
                    }
                } catch (InterruptedException stopped) {
                    Thread.currentThread().interrupt();
                }
            });
            while (System.in.read() != -1) {
                // Closing stdin owns the lifetime of this test client.
            }
        } finally {
            mcp.stop();
            session.connectStop(false, false);
            client.stop();
        }
    }
}
