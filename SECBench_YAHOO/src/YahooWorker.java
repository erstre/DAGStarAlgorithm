import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;

// One instance per deployment device. Properties map operators to routed service IPs.
public final class YahooWorker {
    private final Properties plan = new Properties();
    private final String address;
    private final Map<String, String> campaigns = new ConcurrentHashMap<>();
    private final Map<String, Long> counts = new HashMap<>();
    private final Map<String, BufferedWriter> writers = new HashMap<>();
    private long currentWindow = Long.MIN_VALUE;
    private final int port;
    private static final int GEN_PORT = 8082, TRACK_PORT = 9000;

    YahooWorker(String[] args) throws IOException {
        try (Reader reader = Files.newBufferedReader(Paths.get(args[0]))) { plan.load(reader); }
        address = args[1];
        port = Integer.parseInt(plan.getProperty("workerPort", "7500"));
    }
    static BufferedReader reader(Socket socket) throws IOException {
        return new BufferedReader(new InputStreamReader(socket.getInputStream(), StandardCharsets.US_ASCII));
    }
    static Socket connect(String host, int port) throws IOException, InterruptedException {
        long start = System.nanoTime();
        while (true) {
            Socket socket = new Socket();
            try {
                socket.setTcpNoDelay(true);
                socket.connect(new InetSocketAddress(host, port), 2000);
                return socket;
            } catch (IOException e) {
                socket.close();
                if (System.nanoTime() - start > TimeUnit.MINUTES.toNanos(6)) throw e;
                Thread.sleep(100);
            }
        }
    }
    private BufferedWriter output(String key, String host, int targetPort) throws Exception {
        synchronized (writers) {
            BufferedWriter w = writers.get(key);
            if (w == null) {
                Socket s = connect(host, targetPort);
                w = new BufferedWriter(new OutputStreamWriter(s.getOutputStream(), StandardCharsets.US_ASCII));
                writers.put(key, w);
            }
            return w;
        }
    }
    static void send(BufferedWriter out, String line) throws IOException {
        synchronized (out) { out.write(line); out.write('\n'); out.flush(); }
    }
    void forward(String op, String payload) throws Exception {
        String dest = plan.getProperty(op.equals("lookup") ? "join" : op);
        if (dest.equals(address)) {
            accept(op, payload);
        } else {
            send(output(op, dest, port), op + "," + payload);
        }
    }
    private synchronized long count(String campaign, long window) {
        // The single ordered event flow carries emission timestamps monotonically within a run.
        if (window != currentWindow) {
            counts.clear();
            currentWindow = window;
        }
        return counts.merge(campaign, 1L, Long::sum);
    }
    void accept(String op, String data) throws Exception {
        switch (op) {
            case "filter": {
                String[] event = data.split(",", -1);
                if (event.length != 7) throw new IOException("Invalid source event: " + data);
                if (event[4].equals("view")) forward("map", data);
                return;
            }
            case "map": {
                String[] event = data.split(",", -1);
                forward("join", event[2] + "," + event[6]);
                return;
            }
            case "lookup": {
                if (data.equals("seeded")) {
                    if (campaigns.size() != 1000) throw new IOException("Incomplete initial table");
                    System.out.println("LOOKUP_READY 1000");
                } else {
                    int split = data.indexOf(',');
                    campaigns.put(data.substring(0, split), data.substring(split + 1));
                }
                return;
            }
            case "join": {
                int split = data.indexOf(',');
                String campaign = campaigns.get(data.substring(0, split));
                if (campaign != null) forward("aggregation", campaign + data.substring(split));
                return;
            }
            case "aggregation": {
                int split = data.indexOf(',');
                String campaign = data.substring(0, split);
                String timestamp = data.substring(split + 1);
                long window = Math.floorDiv(Long.parseLong(timestamp), 10_000_000L) * 10_000_000L;
                forward("sink", campaign + "," + window + "," + count(campaign, window) + "," + timestamp);
                return;
            }
            case "sink": send(output("tracker", plan.getProperty("tracker"), TRACK_PORT), data); return;
            default: throw new IOException("Invalid target operator " + op);
        }
    }
    static String ad(int id) { return "ad-" + Integer.toString(10000 + id).substring(1); }
    void updates() throws Exception {
        for (int i = 0; i < 1000; i++) forward("lookup", ad(i) + "," + (i % 100));
        forward("lookup", "seeded");
        Random random = new Random(42);
        long next = System.nanoTime();
        while (true) {
            next += 100_000_000L;
            long wait = next - System.nanoTime();
            if (wait > 0) TimeUnit.NANOSECONDS.sleep(wait);
            forward("lookup", ad(random.nextInt(1000)) + "," + random.nextInt(100));
        }
    }
    void source() throws Exception {
        try (Socket sock = connect(plan.getProperty("generator"), GEN_PORT); BufferedReader in = reader(sock)) {
            String line;
            long n = 0, last = 0;
            while ((line = in.readLine()) != null) {
                int end = line.lastIndexOf(',');
                long stamp = Long.parseLong(line.substring(end + 1));
                if (stamp < 1_000_000_000_000_000L || stamp <= 0) throw new IOException("Expected epoch microseconds");
                if (n++ == 0) System.out.println("FIRST_EMISSION_US " + stamp);
                last = stamp;
                forward("filter", line);
            }
            System.out.println("SOURCE_EOF " + n + " " + last);
        }
    }
    interface Job { void run() throws Exception; }
    static void launch(String name, Job task) {
        Thread t = new Thread(() -> {
            try { task.run(); }
            catch (Throwable e) { System.err.println("FAILED " + name); e.printStackTrace(); System.exit(2); }
        }, name);
        t.start();
    }
    void run() throws Exception {
        try (ServerSocket server = new ServerSocket()) {
            server.bind(new InetSocketAddress(address, port));
            System.out.println("WORKER_READY " + address);
            if (address.equals(plan.getProperty("redis-source"))) launch("redis-source", this::updates);
            if (address.equals(plan.getProperty("source"))) launch("source", this::source);
            while (true) {
                Socket socket = server.accept();
                socket.setTcpNoDelay(true);
                launch("peer", () -> {
                    try (Socket conn = socket; BufferedReader in = reader(conn)) {
                        String line;
                        while ((line = in.readLine()) != null) {
                            int split = line.indexOf(',');
                            accept(line.substring(0, split), line.substring(split + 1));
                        }
                    }
                });
            }
        }
    }
    public static void main(String[] args) throws Exception { new YahooWorker(args).run(); }
}
