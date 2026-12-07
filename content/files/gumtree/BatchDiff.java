import com.github.gumtreediff.actions.SimplifiedChawatheScriptGenerator;
import com.github.gumtreediff.actions.model.Action;
import com.github.gumtreediff.gen.jdt.JdtTreeGenerator;
import com.github.gumtreediff.matchers.Matchers;
import com.github.gumtreediff.tree.Tree;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.Base64;
import java.util.HashMap;
import java.util.Map;

public final class BatchDiff {
    private static final String[] ACTIONS = {
        "insert-node", "insert-tree", "delete-node", "delete-tree", "update-node", "move-tree"
    };

    private static Tree parse(String encoded) throws Exception {
        String source = new String(Base64.getDecoder().decode(encoded), StandardCharsets.UTF_8);
        return new JdtTreeGenerator().generateFrom().string(source).getRoot();
    }

    public static void main(String[] args) throws Exception {
        try (BufferedReader input = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
            String line;
            while ((line = input.readLine()) != null) {
                String[] fields = line.split("\t", -1);
                try {
                    Tree before = parse(fields[1]);
                    Tree after = parse(fields[2]);
                    var mapping = Matchers.getInstance().getMatcher().match(before, after);
                    Map<String, Integer> counts = new HashMap<>();
                    for (Action action : new SimplifiedChawatheScriptGenerator().computeActions(mapping)) {
                        counts.merge(action.getName(), 1, Integer::sum);
                    }
                    StringBuilder row = new StringBuilder(fields[0]);
                    for (String kind : ACTIONS) {
                        row.append('\t').append(counts.getOrDefault(kind, 0));
                    }
                    System.out.println(row);
                } catch (Exception | StackOverflowError error) {
                    System.out.println(fields[0] + "\tERROR\t" + error.getClass().getSimpleName());
                }
            }
        }
    }
}
