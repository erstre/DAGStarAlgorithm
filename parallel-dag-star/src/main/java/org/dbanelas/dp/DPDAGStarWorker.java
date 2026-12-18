package org.dbanelas.dp;

import org.dbanelas.Configuration;
import org.dbanelas.Operator;
import org.dbanelas.PartialGraph;

import java.util.*;
import java.util.concurrent.atomic.AtomicReference;

public class DPDAGStarWorker implements Runnable {

    private final int k;

    // Private priority queue of the worker
    private final PriorityQueue<PartialGraph> Q_k;

    // G*: the only state shared by the workers
    private final AtomicReference<PartialGraph> Gstar;

    private final double latencyThreshold;

    private long iterations = 0;
    private long generated = 0;
    private long pruned = 0;

    public DPDAGStarWorker(int k,
                           PriorityQueue<PartialGraph> Q_k,
                           AtomicReference<PartialGraph> Gstar,
                           double latencyThreshold) {
        this.k = k;
        this.Q_k = Q_k;
        this.Gstar = Gstar;
        this.latencyThreshold = latencyThreshold;
    }

    /**
     * Main worker loop: DAG* on the private queue Q_k
     */
    @Override
    public void run() {
        System.out.println("Thread " + k + " starting with " + Q_k.size() + " seed states.");

        while (!Q_k.isEmpty()) {
            // Dequeue the partial graph with the lowest estimated cost
            PartialGraph g = Q_k.poll();
            iterations++;

            // f(g) >= Real(G*): no ANOC graph that contains g, or a partial graph left in Q_k, is cheaper than G*
            if (g.getFCost() >= real(Gstar.get())) {
                break;
            }

            // g is ANOC: no partial graph left in Q_k leads to a cheaper ANOC graph, so update G* and stop
            if (g.isSolution()) {
                updateGstar(g);
                break;
            }

            // Rule 1: insert one node that meets Rule 2
            List<Operator> candidates = g.getCandidateNodes();
            if (candidates.isEmpty()) {
                throw new IllegalStateException("No candidate nodes available for expansion, but solution not found.");
            }
            Operator newNode = candidates.get(0);

            for (Configuration newNode_i : newNode.validConfigurations()) {
                PartialGraph tmpG = g.expand(newNode, newNode_i);
                generated++;

                if (tmpG.getFCost() > latencyThreshold) {
                    // Prune against Latency Threshold
                    pruned++;
                    continue;
                }

                if (tmpG.getFCost() < real(Gstar.get())) {
                    Q_k.add(tmpG);
                }
            }
        }

        // Nothing left in Q_k can improve G*
        Q_k.clear();

        System.out.println("Thread " + k + " terminating. Iterations: " + iterations
                + ", generated states: " + generated + ", pruned states: " + pruned);
    }

    /**
     * Replaces G* by g if Real(g) < Real(G*). If another worker has changed G* since the read,
     * reads G* again and repeats the comparison (CAS loop).
     */
    private void updateGstar(PartialGraph g) {
        while (true) {
            PartialGraph current = Gstar.get();
            if (g.getGCost() >= real(current)) {
                return;
            }
            if (Gstar.compareAndSet(current, g)) {
                return;
            }
        }
    }

    // Real(G), with Real(null) = +inf
    private static double real(PartialGraph G) {
        return G == null ? Double.POSITIVE_INFINITY : G.getGCost();
    }
}