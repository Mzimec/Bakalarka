package magic.model.choice;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import magic.ai.MagicAI;
import magic.ai.MagicAIImpl;
import magic.data.CardDefinitions;
import magic.data.DeckType;
import magic.data.DuelConfig;
import magic.model.MagicCard;
import magic.model.MagicDeck;
import magic.model.MagicDuel;
import magic.model.MagicGame;
import magic.model.MagicGameLog;
import magic.model.MagicPermanent;
import magic.model.MagicPermanentState;
import magic.model.MagicPlayer;
import magic.model.MagicRandom;
import magic.model.MagicSource;
import magic.model.MagicType;
import magic.model.event.MagicEvent;
import magic.model.event.MagicSourceActivation;
import magic.model.phase.MagicPhaseType;
import magic.model.player.AiProfile;
import magic.utility.MagicSystem;
import magic.utility.ProgressReporter;
import org.json.JSONArray;
import org.json.JSONObject;

/** Drive the real Magarena game loop with one native Cards pilot on JSON Lines. */
public final class CardsDuel {
    private static final PrintStream wire = System.out;
    private static final BufferedReader replies = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));

    private static MagicDeck deck(String names) {
        MagicDeck deck = new MagicDeck();
        deck.setDeckType(DeckType.Custom);
        for (String name : names.split("\n")) {
            deck.add(CardDefinitions.getCard(name));
        }
        if (!deck.isValid()) throw new IllegalArgumentException("Invalid deck for Magarena.");
        return deck;
    }

    private static String id(MagicCard card) {
        return "c" + card.getId();
    }

    private static String id(MagicPermanent permanent) {
        return "p" + permanent.getId();
    }

    private static JSONObject visibleCard(MagicCard card) throws Exception {
        return new JSONObject().put("id", id(card)).put("name", card.getName());
    }

    private static JSONObject visiblePermanent(MagicPermanent permanent) throws Exception {
        if (permanent.isToken() || permanent.getOwner() != permanent.getController()) {
            throw new IllegalStateException("Unsupported projected permanent: " + permanent.getName());
        }
        return new JSONObject().put("id", id(permanent)).put("name", permanent.getName())
            .put("tapped", permanent.isTapped()).put("summoning_sick", permanent.hasState(MagicPermanentState.Summoned))
            .put("marked_damage", permanent.getDamage());
    }

    private static JSONObject player(MagicPlayer player, MagicPlayer active, boolean ours) throws Exception {
        JSONObject view = new JSONObject().put("is_you", ours).put("is_active", player == active)
            .put("life", player.getLife()).put("library_size", player.getLibrary().size()).put("hand_size", player.getHandSize());
        if (ours) {
            JSONArray hand = new JSONArray();
            for (MagicCard card : player.getHand()) hand.put(visibleCard(card));
            view.put("hand", hand);
        }
        JSONArray battlefield = new JSONArray();
        for (MagicPermanent permanent : player.getPermanents()) battlefield.put(visiblePermanent(permanent));
        JSONArray yard = new JSONArray();
        for (MagicCard card : player.getGraveyard()) yard.put(visibleCard(card));
        JSONArray exile = new JSONArray();
        for (MagicCard card : player.getExile()) exile.put(visibleCard(card));
        return view.put("battlefield", battlefield).put("graveyard", yard).put("exile", exile);
    }

    private static JSONObject ask(MagicGame game, MagicPhaseType step, JSONArray choices) throws Exception {
        return ask(game, step, choices, 0);
    }

    private static JSONObject ask(MagicGame game, MagicPhaseType step, JSONArray choices, int discards) throws Exception {
        String context = step == MagicPhaseType.FirstMain ? "PRECOMBAT_MAIN"
            : step == MagicPhaseType.SecondMain ? "POSTCOMBAT_MAIN" : step.name();
        MagicPlayer active = game.getTurnPlayer();
        JSONObject event = new JSONObject().put("action_type", "GAME_SELECT").put("choices", choices)
            .put("context", "T" + game.getTurn() + " " + context + " (Magarena)")
            .put("land_drops_used", game.getLandsPlayed())
            .put("board", new JSONArray().put(player(game.getPlayer(0), active, true)).put(player(game.getPlayer(1), active, false)));
        if (discards > 0) {
            event.put("action_type", "GAME_TARGET").put("message", "discard").put("discard_count", discards);
        }
        if (step == MagicPhaseType.DeclareAttackers) {
            event.put("combat_phase", "declare_attackers");
        } else if (step == MagicPhaseType.DeclareBlockers) {
            JSONArray attackers = new JSONArray();
            JSONArray combat = new JSONArray();
            for (MagicPermanent permanent : active.getPermanents()) {
                if (!permanent.isAttacking()) continue;
                JSONObject attacker = visiblePermanent(permanent);
                attackers.put(attacker);
                combat.put(new JSONObject().put("attackers", new JSONArray().put(attacker)));
            }
            event.put("combat_phase", "declare_blockers").put("incoming_attackers", attackers).put("combat", combat);
        }
        wire.println(new JSONObject().put("type", "decision").put("request", event));
        String reply = replies.readLine();
        if (reply == null) throw new IllegalStateException("Cards pilot closed the decision pipe.");
        return new JSONObject(reply);
    }

    private static Object[] discard(MagicGame game, MagicEvent event, List<Object[]> options) throws Exception {
        Map<String, MagicCard> hand = new HashMap<>();
        JSONArray choices = new JSONArray();
        for (MagicCard card : event.getPlayer().getHand()) {
            hand.put(id(card), card);
            choices.put(visibleCard(card));
        }
        int count = ((MagicCardChoiceResult) options.get(0)[0]).size();
        JSONArray selected = ask(game, MagicPhaseType.Cleanup, choices, count).getJSONArray("discards");
        if (selected.length() != count) throw new IllegalStateException("Wrong number of cleanup discards.");
        MagicCardChoiceResult result = new MagicCardChoiceResult();
        for (int i = 0; i < count; ++i) {
            MagicCard card = hand.remove(selected.getString(i));
            if (card == null) throw new IllegalStateException("Invalid cleanup discard.");
            result.add(card);
        }
        return new Object[]{result};
    }

    private static Object[] priority(MagicGame game, MagicEvent event, List<Object[]> options, boolean legalMenu) throws Exception {
        Map<String, Object[]> byName = new HashMap<>();
        Map<String, Object[]> byId = new HashMap<>();
        Object[] pass = null;
        for (Object[] option : options) {
            MagicPlayChoiceResult choice = (MagicPlayChoiceResult) option[0];
            if (choice.sourceActivation == null) {
                pass = option;
            } else if (choice.sourceActivation.source instanceof MagicCard) {
                MagicCard card = (MagicCard) choice.sourceActivation.source;
                byId.put(id(card), option);
                byName.putIfAbsent(card.getName(), option);
            } else {
                throw new IllegalStateException("Unsupported priority action: " + choice);
            }
        }
        if (legalMenu) {
            // Magarena's AI menu can prune legal land plays. Ask the rules
            // for the human-legal spell and land choices at this boundary.
            byId.clear();
            byName.clear();
            MagicPlayer player = event.getPlayer();
            for (MagicSourceActivation<? extends MagicSource> activation : player.getSourceActivations()) {
                if (!(activation.source instanceof MagicCard) || !activation.canPlay(game, player, false)) continue;
                MagicCard card = (MagicCard) activation.source;
                Object[] option = {new MagicPlayChoiceResult(activation)};
                byId.put(id(card), option);
                byName.putIfAbsent(card.getName(), option);
            }
            if (!byId.isEmpty()) pass = new Object[]{MagicPlayChoiceResult.PASS};
        }
        if (byName.isEmpty() && pass != null) return pass;
        if (!game.getStack().isEmpty() || !game.getPhase().getType().isMain() || pass == null) {
            throw new IllegalStateException("Expected a main-phase priority menu with pass.");
        }
        JSONArray choices = new JSONArray();
        Map<String, Object[]> mapped = new HashMap<>();
        // Magarena's artificial menu collapses identical in-hand copies. The supported cards have no card-local history.
        for (MagicCard card : event.getPlayer().getHand()) {
            Object[] choice = byId.getOrDefault(id(card), byName.get(card.getName()));
            if (choice == null) continue;
            choices.put(visibleCard(card).put("action", card.hasType(MagicType.Land) ? "land" : "cast"));
            mapped.put(id(card), choice);
        }
        String choice = ask(game, game.getPhase().getType(), choices).getString("choice");
        if ("no".equals(choice)) return pass;
        if (!mapped.containsKey(choice)) throw new IllegalStateException("Unmapped priority action: " + choice);
        return mapped.get(choice);
    }

    private static Object[] combat(MagicGame game, MagicPlayer player, boolean attack) throws Exception {
        Map<String, MagicPermanent> available = new LinkedHashMap<>();
        Map<String, MagicPermanent> attackers = new HashMap<>();
        for (MagicPermanent permanent : player.getOpponent().getPermanents()) {
            if (permanent.isAttacking()) attackers.put(id(permanent), permanent);
        }
        JSONArray choices = new JSONArray();
        for (MagicPermanent permanent : player.getPermanents()) {
            boolean eligible = attack ? permanent.canAttack() : permanent.canBlock()
                && attackers.values().stream().anyMatch(a -> a.canBeBlocked(player) && permanent.canBlock(a));
            if (eligible) {
                available.put(id(permanent), permanent);
                choices.put(visiblePermanent(permanent).put("choice_type", attack ? "attacker" : "blocker"));
            }
        }
        JSONObject action = available.isEmpty() ? new JSONObject().put("choice", "no")
            : ask(game, attack ? MagicPhaseType.DeclareAttackers : MagicPhaseType.DeclareBlockers, choices);
        Set<String> used = new HashSet<>();
        if (attack) {
            MagicDeclareAttackersResult result = new MagicDeclareAttackersResult();
            if (action.has("attackers")) {
                for (String choice : action.getString("attackers").split(",")) {
                    if (!used.add(choice) || !available.containsKey(choice)) {
                        throw new IllegalStateException("Illegal attack: " + choice);
                    }
                    result.add(available.get(choice));
                }
            }
            return new Object[]{result};
        }
        MagicDeclareBlockersResult result = new MagicDeclareBlockersResult(0, 0);
        Map<String, List<MagicCombatCreature>> byAttacker = new LinkedHashMap<>();
        if (action.has("blockers")) {
            for (String pair : action.getString("blockers").split(",")) {
                String[] ids = pair.split(":");
                MagicPermanent blocker = available.get(ids[0]);
                MagicPermanent attacker = attackers.get(ids[1]);
                if (blocker == null || attacker == null || !used.add(ids[0])
                        || !attacker.canBeBlocked(player) || !blocker.canBlock(attacker)) {
                    throw new IllegalStateException("Illegal block: " + pair);
                }
                List<MagicCombatCreature> group = byAttacker.get(ids[1]);
                if (group == null) {
                    group = new ArrayList<>();
                    group.add(new MagicCombatCreature(attacker));
                    byAttacker.put(ids[1], group);
                }
                group.add(new MagicCombatCreature(blocker));
            }
        }
        for (List<MagicCombatCreature> group : byAttacker.values()) result.add(group.toArray(new MagicCombatCreature[0]));
        return new Object[]{result};
    }

    public static void main(String[] args) throws Exception {
        System.setOut(System.err);
        MagicSystem.initialize(new ProgressReporter());
        if (System.getProperty("game.log") != null) MagicGameLog.initialize();
        MagicAI.setMaxThreads(Integer.parseInt(args[6]));
        MagicAIImpl ai = MagicAIImpl.valueOf(args[2]);
        boolean sharedMulligan = args.length > 7 && args[7].equals("1");
        int level = Integer.parseInt(args[3]);
        int seed = Integer.parseInt(args[4]);
        DuelConfig config = new DuelConfig();
        config.setNrOfGames(1);
        config.setPlayerProfile(0, AiProfile.create("Cards", MagicAIImpl.MMAB, 1));
        config.setPlayerProfile(1, AiProfile.create("Magarena", ai, level));
        config.getPlayerConfig(0).setDeck(deck(args[0]));
        config.getPlayerConfig(1).setDeck(deck(args[1]));
        MagicDuel duel = new MagicDuel(config);
        duel.setStartPlayer(Integer.parseInt(args[5]));
        MagicRandom.setRNGState(seed);
        MagicGame game = duel.nextGame();
        game.setArtificial(true);
        int opponentDecisions = 0;
        long opponentChoiceNanos = 0;
        int decisions = 0;
        while (game.advanceToNextEventWithChoice()) {
            if (++decisions > 8000 || game.getTurn() > 200) throw new IllegalStateException("Magarena match limit reached.");
            MagicEvent event = game.getNextEvent();
            MagicChoice choice = event.getChoice();
            Object[] selected;
            if (sharedMulligan && choice instanceof MagicMulliganChoice) {
                selected = event.getArtificialChoiceResults(game).get(0);
            } else if (sharedMulligan && choice instanceof MagicScryChoice
                    && event.getSource() == MagicSource.NONE) {
                selected = new Object[]{MagicChoice.NO_CHOICE};
            } else if (event.getPlayer().getIndex() == 1) {
                long started = System.nanoTime();
                selected = ai.getAI().findNextEventChoiceResults(game, event.getPlayer());
                opponentChoiceNanos += System.nanoTime() - started;
                ++opponentDecisions;
            } else if (choice instanceof MagicMulliganChoice) {
                selected = new Object[]{MagicChoice.NO_CHOICE};
            } else if (choice instanceof MagicDeclareAttackersChoice || choice instanceof MagicDeclareBlockersChoice) {
                selected = combat(game, event.getPlayer(), choice instanceof MagicDeclareAttackersChoice);
            } else {
                List<Object[]> options = event.getArtificialChoiceResults(game);
                boolean legalMenu = sharedMulligan && choice instanceof MagicPlayChoice
                    && event.getPlayer() == game.getTurnPlayer() && game.getStack().isEmpty()
                    && game.getPhase().getType().isMain();
                if (legalMenu) selected = priority(game, event, options, true);
                else if (options.size() == 1) selected = options.get(0);
                else if (choice instanceof MagicPlayChoice) selected = priority(game, event, options, false);
                else if (sharedMulligan && choice instanceof MagicCardChoice
                        && game.getPhase().getType() == MagicPhaseType.Cleanup) {
                    selected = discard(game, event, options);
                }
                else throw new IllegalStateException("Unsupported Cards decision in Magarena: " + choice.getClass().getName());
            }
            game.executeNextEvent(selected);
        }
        MagicPlayer winner = game.getWinner();
        wire.println(new JSONObject().put("type", "result").put("winner", winner == null ? JSONObject.NULL : winner.getIndex())
            .put("turn", game.getTurn()).put("opponent_decisions", opponentDecisions)
            .put("opponent_choice_ns", opponentChoiceNanos)
            .put("life", new JSONArray().put(game.getPlayer(0).getLife()).put(game.getPlayer(1).getLife())));
        MagicGameLog.close();
        System.exit(0);
    }
}
