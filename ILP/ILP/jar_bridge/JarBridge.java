import org.dbanelas.*;
import org.dbanelas.cost.CostModel;

import java.io.*;
import java.lang.reflect.Method;
import java.nio.file.*;
import java.util.*;

public class JarBridge {
    static boolean isRiot(String wf) {
        return wf.equals("etl") || wf.equals("pred") || wf.equals("stats") || wf.equals("train");
    }

    static Workflow load(String wf, int size, String base, String rootplan) throws Exception {
        if (!base.endsWith("/")) base = base + "/";
        Workflow w;
        if (isRiot(wf)) {
            Method m = Runner.class.getDeclaredMethod("loadRiotWorkflow", String.class, int.class, String.class);
            m.setAccessible(true);
            w = (Workflow) m.invoke(null, wf, size, base);
        } else {
            Method m = Runner.class.getDeclaredMethod("loadFitiotWorkflow", int.class, String.class);
            m.setAccessible(true);
            w = (Workflow) m.invoke(null, size, base);
        }
        if (rootplan.equals("hardcoded")) {
            Map<String, Configuration> rp = RootPlans.hardcoded(wf, size);
            if (rp == null) throw new IllegalStateException("no hard-coded root plan for " + wf + " " + size);
            w.setRootPlan(PartialGraph.createPlanFromPlacements(w, rp));
        }
        return w;
    }

    public static void main(String[] a) throws Exception {
        String mode = a[0], wf = a[1].toLowerCase();
        int size = Integer.parseInt(a[2]);
        Workflow w = load(wf, size, a[3], a[4]);
        CostModel cm = w.getCostModel();
        String S = w.getStartNodeId(), E = w.getEndNodeId();
        if (mode.equals("export")) {
            try (PrintWriter out = new PrintWriter(new BufferedWriter(new FileWriter(a[5])))) {
                out.println("WORKFLOW " + wf + " " + size);
                for (Operator op : w.getNodes().values()) {
                    if (op.id().equals(S) || op.id().equals(E)) continue;
                    out.println("OP " + op.id());
                    for (Configuration c : op.validConfigurations())
                        out.println("CONF " + c.deviceID() + " " + c.platformID() + " " + Double.toString(cm.processingCost(op.id(), c)));
                }
                for (Operator op : w.getNodes().values()) {
                    if (op.id().equals(S) || op.id().equals(E)) continue;
                    for (String p : op.predecessors())
                        if (!p.equals(S)) out.println("EDGE " + p + " " + op.id());
                }
                PartialGraph root = w.getRootPlan();
                if (root != null && a[4].equals("hardcoded"))
                    for (Map.Entry<String, Configuration> e : root.getAssignments().entrySet())
                        if (!e.getKey().equals(S) && !e.getKey().equals(E))
                            out.println("ROOT " + e.getKey() + " " + e.getValue().deviceID() + " " + e.getValue().platformID());
            }
            System.err.println("exported " + (w.getNodes().size() - 2) + " operators -> " + a[5]);
        } else if (mode.equals("eval")) {
            Map<String, String[]> plan = new HashMap<>();
            for (String line : Files.readAllLines(Paths.get(a[5]))) {
                String[] t = line.trim().split("\\s+");
                if (t.length == 3) plan.put(t[0], new String[]{t[1], t[2]});
            }
            PartialGraph g = new PartialGraph(w);
            int guard = 0;
            while (!g.isSolution() && guard++ < 10000) {
                Operator op = g.getCandidateNodes().get(0);
                Configuration conf = null;
                if (plan.containsKey(op.id())) {
                    String[] dp = plan.get(op.id());
                    for (Configuration c : op.validConfigurations())
                        if (c.deviceID().equals(dp[0]) && c.platformID().equals(dp[1])) conf = c;
                    if (conf == null) throw new IllegalStateException("configuration not valid in the jar: " + op.id() + " " + dp[0] + " " + dp[1]);
                } else {
                    conf = op.validConfigurations().get(0);
                }
                g = g.expand(op, conf);
            }
            System.out.println("JAR_EVAL real_cost=" + g.getGCost() + " migration_cost=" + g.getMigrationCost()
                    + " total_with_migration=" + (g.getGCost() + g.getMigrationCost()));
        } else {
            throw new IllegalArgumentException("mode must be export or eval");
        }
    }
}
