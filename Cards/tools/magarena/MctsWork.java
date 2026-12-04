package magic.ai;

import groovyjarjarasm.asm.ClassReader;
import groovyjarjarasm.asm.ClassVisitor;
import groovyjarjarasm.asm.ClassWriter;
import groovyjarjarasm.asm.MethodVisitor;
import groovyjarjarasm.asm.Opcodes;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.concurrent.atomic.AtomicInteger;
import magic.data.LRUCache;

/** Counts explicit simulated choices in the installed Magarena MCTS. */
public final class MctsWork {
    private static final String HOOK = "magic/ai/MctsWork";
    private static final int CHOICE_LIMIT = Integer.getInteger("cards.mcts.choiceBudget", 0);
    private static final boolean REUSE_CACHE = !Boolean.getBoolean("cards.mcts.disableCache");
    private static final InheritableThreadLocal<Counts> CURRENT = new InheritableThreadLocal<>();

    private static final class Counts {
        final AtomicInteger tree = new AtomicInteger();
        final AtomicInteger forced = new AtomicInteger();
        final AtomicInteger rollout = new AtomicInteger();

        int total() {
            return tree.get() + forced.get() + rollout.get();
        }
    }

    public static void begin(LRUCache<?, ?> cache) {
        if (!REUSE_CACHE) cache.clear();
        CURRENT.set(new Counts());
    }

    public static void choice(int kind) {
        Counts counts = CURRENT.get();
        if (kind == 0) counts.tree.incrementAndGet();
        else if (kind == 1) counts.forced.incrementAndGet();
        else counts.rollout.incrementAndGet();
    }

    public static long budgetClock() {
        // Keep the original deadline as a bound if the choice target is slow to reach.
        return CHOICE_LIMIT > 0 && CURRENT.get().total() >= CHOICE_LIMIT
            ? Long.MAX_VALUE : System.currentTimeMillis();
    }

    public static void finish() {
        Counts counts = CURRENT.get();
        CURRENT.remove();
        if (counts.total() > 0) {
            System.err.printf("MCTS_WORK target=%d cache=%b tree=%d forced=%d rollout=%d%n",
                              CHOICE_LIMIT, REUSE_CACHE, counts.tree.get(), counts.forced.get(), counts.rollout.get());
        }
    }

    /** Patch a copy of the MCTSAI class into this benchmark's classpath. */
    public static void main(String[] args) throws Exception {
        ClassReader original = new ClassReader("magic.ai.MCTSAI");
        ClassWriter writer = new ClassWriter(original, ClassWriter.COMPUTE_MAXS);
        final int[] choiceSites = new int[3];
        final int[] boundarySites = new int[3]; // begin, finish, deadline
        original.accept(new ClassVisitor(Opcodes.ASM5, writer) {
            @Override
            public MethodVisitor visitMethod(int access, String name, String descriptor,
                                             String signature, String[] exceptions) {
                MethodVisitor visitor = super.visitMethod(access, name, descriptor, signature, exceptions);
                boolean root = name.equals("findNextEventChoiceResults");
                boolean update = name.equals("TreeUpdate");
                int kind = name.equals("growTree") ? 0
                    : name.equals("getNextChoices") ? 1 : name.equals("runSimulation") ? 2 : -1;
                if (!root && !update && kind < 0) return visitor;
                return new MethodVisitor(Opcodes.ASM5, visitor) {
                    @Override
                    public void visitCode() {
                        super.visitCode();
                        if (root) {
                            super.visitVarInsn(Opcodes.ALOAD, 0);
                            super.visitFieldInsn(Opcodes.GETFIELD, "magic/ai/MCTSAI", "CACHE", "Lmagic/data/LRUCache;");
                            super.visitMethodInsn(Opcodes.INVOKESTATIC, HOOK, "begin", "(Lmagic/data/LRUCache;)V", false);
                            boundarySites[0]++;
                        }
                    }

                    @Override
                    public void visitInsn(int opcode) {
                        if (root && opcode == Opcodes.ARETURN) {
                            super.visitMethodInsn(Opcodes.INVOKESTATIC, HOOK, "finish", "()V", false);
                            boundarySites[1]++;
                        }
                        super.visitInsn(opcode);
                    }

                    @Override
                    public void visitMethodInsn(int opcode, String owner, String method, String desc, boolean itf) {
                        if (update && owner.equals("java/lang/System") && method.equals("currentTimeMillis")
                                && desc.equals("()J")) {
                            super.visitMethodInsn(Opcodes.INVOKESTATIC, HOOK, "budgetClock", "()J", false);
                            boundarySites[2]++;
                            return;
                        }
                        if (kind >= 0 && owner.equals("magic/model/MagicGame") && method.equals("executeNextEvent")
                                && desc.equals("([Ljava/lang/Object;)V")) {
                            super.visitInsn(Opcodes.ICONST_0 + kind);
                            super.visitMethodInsn(Opcodes.INVOKESTATIC, HOOK, "choice", "(I)V", false);
                            choiceSites[kind]++;
                        }
                        super.visitMethodInsn(opcode, owner, method, desc, itf);
                    }
                };
            }
        }, 0);
        if (choiceSites[0] != 2 || choiceSites[1] != 1 || choiceSites[2] != 1
                || boundarySites[0] != 1 || boundarySites[1] != 2 || boundarySites[2] != 1) {
            throw new IllegalStateException("Unsupported Magarena MCTSAI bytecode");
        }
        Path target = Paths.get(args[0]).resolve("magic/ai/MCTSAI.class");
        Files.createDirectories(target.getParent());
        Files.write(target, writer.toByteArray());
    }
}
