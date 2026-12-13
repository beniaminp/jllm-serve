import org.robomiri.jllm.model.*;
import java.nio.file.*;
import java.security.MessageDigest;
import java.util.*;
import java.util.stream.*;
public class ConvAll {
  static String sha(Path p) throws Exception {
    MessageDigest md = MessageDigest.getInstance("SHA-256");
    md.update(Files.readAllBytes(p));
    return HexFormat.of().formatHex(md.digest());
  }
  public static void main(String[] a) throws Exception {
    Path root = Path.of(a[0]);
    List<String> only = a.length > 1 ? Arrays.asList(a[1].split(",")) : null;
    String[] quants = {"q4", "q8", "q2k", "q6k"};
    String[] heads = {"q8", "q6k"};
    List<Path> dirs;
    try (Stream<Path> s = Files.list(root)) { dirs = s.filter(Files::isDirectory).sorted().toList(); }
    for (Path d : dirs) {
      String fam = d.getFileName().toString();
      if (only != null && !only.contains(fam)) continue;
      for (String q : quants) for (String h : heads) {
        QType qt = QType.parse(q), ht = QType.parseHead(h);
        String res;
        try {
          ModelConverter.convert(d, Architecture.load(d), qt, ht, ShardProvider.local(d), null);
          Path bin = QuantFile.binPath(d, qt, ht), js = QuantFile.jsonPath(d, qt, ht);
          res = sha(bin) + "\t" + sha(js) + "\t" + Files.size(bin);
        } catch (Throwable t) {
          res = "ERR\t" + String.valueOf(t.getMessage()).replace('\n', ' ').replace('\t', ' ');
        } finally {
          QuantFile.delete(d, qt, ht);
        }
        System.out.println(fam + "\t" + q + "\t" + h + "\t" + res);
      }
    }
  }
}
