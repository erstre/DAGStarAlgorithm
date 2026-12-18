package org.dbanelas.dp;

import org.dbanelas.Configuration;
import org.dbanelas.Operator;
import org.dbanelas.OptimalSearchAlgorithm;
import org.dbanelas.PartialGraph;
import org.dbanelas.Workflow;

import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicReference;

public class DPDAGStar implements OptimalSearchAlgorithm {

    private final Workflow graph;
    private final int K; // number of workers
    private final double latencyThreshold;

    public DPDAGStar(Workflow graph, int K, double latencyThreshold) {
        if (K < 1) {
            throw new IllegalArgumentException("At least one worker is required.");
        }
        this.graph = graph;
        this.K = K;
        this.latencyThreshold = latencyThreshold;
    }

    /**
     * Solves the optimal workflow execution problem.
     * @return The optimal PartialGraph (ANOC) or null if no solution exists.
     */
    public PartialGraph solve() {
        // Seeding: split the search space into disjoint partitions
        List<PartialGraph> S = seeding();

        // Distribute the seed graphs of S evenly over Q_1, ..., Q_K
        List<PriorityQueue<PartialGraph>> Q = distribute(S);

        // G*: best ANOC graph found by any worker, shared by all workers (null: Real(G*) = +inf)
        AtomicReference<PartialGraph> Gstar = new AtomicReference<>(null);

        List<DPDAGStarWorker> workers = new ArrayList<>();
        for (int k = 0; k < K; k++) {
            workers.add(new DPDAGStarWorker(k, Q.get(k), Gstar, latencyThreshold));
        }

        ExecutorService executor = Executors.newFixedThreadPool(K);
        try {
            List<Future<?>> futures = new ArrayList<>();
            for (DPDAGStarWorker worker : workers) {
                futures.add(executor.submit(worker));
            }
            // Return G* once all workers have stopped
            for (Future<?> future : futures) {
                future.get();
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return null;
        } catch (ExecutionException e) {
            throw new IllegalStateException("Worker failed.", e.getCause());
        } finally {
            executor.shutdownNow();
        }

        return Gstar.get();
    }

    /**
     * Starts from S = {g_0}, where g_0 contains only the START node. Each round selects a node newNode
     * that meets Rule 2 and replaces every g in S by its extensions with newNode, one per configuration.
     * Stops once |S| >= K, or if S is empty or no node meets Rule 2 (then S holds ANOC graphs).
     */
    private List<PartialGraph> seeding() {
        List<PartialGraph> S = new ArrayList<>();
        S.add(new PartialGraph(graph));

        do {
            // All graphs of S contain the same nodes, so newNode meets Rule 2 in all of them
            List<Operator> candidates = S.get(0).getCandidateNodes();
            if (candidates.isEmpty()) {
                break;
            }
            Operator newNode = candidates.get(0);

            List<PartialGraph> extensions = new ArrayList<>();
            for (PartialGraph g : S) {
                for (Configuration newNode_i : newNode.validConfigurations()) {
                    PartialGraph tmpG = g.expand(newNode, newNode_i);
                    if (tmpG.getFCost() > latencyThreshold) {
                        // Prune against Latency Threshold
                        continue;
                    }
                    extensions.add(tmpG);
                }
            }
            S = extensions;
        } while (S.size() < K && !S.isEmpty());

        return S;
    }

    /**
     * Sorts the seed graphs by f and deals them round-robin to Q_1, ..., Q_K,
     * so the numbers of seed graphs in any two queues differ by at most one.
     */
    private List<PriorityQueue<PartialGraph>> distribute(List<PartialGraph> S) {
        List<PartialGraph> seeds = new ArrayList<>(S);
        seeds.sort(Comparator.comparingDouble(PartialGraph::getFCost));

        List<PriorityQueue<PartialGraph>> Q = new ArrayList<>();
        for (int k = 0; k < K; k++) {
            Q.add(new PriorityQueue<>()); // Uses PartialGraph.compareTo which compares f costs.
        }
        for (int i = 0; i < seeds.size(); i++) {
            Q.get(i % K).add(seeds.get(i));
        }
        return Q;
    }
}