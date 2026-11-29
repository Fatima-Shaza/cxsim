// Reads a DAG with latent nodes and prints Tetrad's PAG (DagToPag, complete rule set).
// Input lines:  NODE <name> <0|1 latent>   |   EDGE <parent> <child>   |   TIER <name> <int>  (optional)
// Output lines: <node1> <node2> <endpoint at node1> <endpoint at node2>   (TAIL / ARROW / CIRCLE)
import edu.cmu.tetrad.data.Knowledge;
import edu.cmu.tetrad.graph.*;
import edu.cmu.tetrad.search.utils.DagToPag;
import java.nio.file.*;
import java.util.*;

public class TetradDagToPag {
    public static void main(String[] args) throws Exception {
        Map<String, Node> nodes = new LinkedHashMap<>();
        List<String[]> edges = new ArrayList<>();
        Knowledge knowledge = new Knowledge();
        boolean useKnowledge = false;
        for (String line : Files.readAllLines(Path.of(args[0]))) {
            String[] t = line.trim().split("\\s+");
            if (t[0].equals("NODE")) {
                GraphNode n = new GraphNode(t[1]);
                if (t[2].equals("1")) n.setNodeType(NodeType.LATENT);
                nodes.put(t[1], n);
            } else if (t[0].equals("EDGE")) {
                edges.add(t);
            } else if (t[0].equals("TIER")) {
                knowledge.addToTier(Integer.parseInt(t[2]), t[1]);
                useKnowledge = true;
            }
        }
        Graph dag = new EdgeListGraph(new ArrayList<>(nodes.values()));
        for (String[] e : edges) dag.addDirectedEdge(nodes.get(e[1]), nodes.get(e[2]));
        DagToPag d2p = new DagToPag(dag);
        d2p.setCompleteRuleSetUsed(true);
        if (useKnowledge) d2p.setKnowledge(knowledge);
        Graph pag = d2p.convert();
        for (Edge e : pag.getEdges()) {
            System.out.println(e.getNode1().getName() + " " + e.getNode2().getName() + " "
                    + e.getEndpoint1() + " " + e.getEndpoint2());
        }
    }
}
