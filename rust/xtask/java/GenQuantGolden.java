import org.robomiri.jllm.model.Ggml;
import org.robomiri.jllm.model.Q2K;
import org.robomiri.jllm.model.Q6K;
import org.robomiri.jllm.model.QTensor;
import org.robomiri.jllm.model.QType;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Golden data from the Java engine for the Rust port of package F2 (rust/docs/02-formats.md).
 *
 * <pre>
 *   quant OUTDIR            quantizes fixed rows with QTensor.quantize (Q4_0, Q8_0, Q2_K, Q6_K) and writes, per case,
 *                           NAME.in.f32 (input), NAME.q (the data segment up to the end of the scale region),
 *                           NAME.deq.f32 (QTensor.dequantizeRow of every row), index.json (also the dot products
 *                           of Q2K.dotRow / Q6K.dotRow against NAME.x.f32 as raw float bits)
 *   check-dequant DIR       decodes DIR/*.bin (golden/dequant-extra, made by xtask/py/make_dequant_extra.py) with the
 *                           Java Ggml dequantizers and compares bit for bit with DIR/*.f32 (the Python oracle)
 * </pre>
 * Run by xtask/scripts/gen-quant-golden.sh (needs a JDK with the FFM API; Java 21 needs --enable-preview).
 */
public final class GenQuantGolden {

    private static final List<String> index = new ArrayList<>();

    public static void main(String[] args) throws Exception {
        switch (args[0]) {
            case "quant" -> quant(Path.of(args[1]));
            case "check-dequant" -> checkDequant(Path.of(args[1]));
            default -> throw new IllegalArgumentException(args[0]);
        }
    }

    // ------------------------------------------------------------------ quantizers

    private static float[] gauss(Random rnd, int cols, double sigma, boolean outlier) {
        float[] r = new float[cols];
        for (int i = 0; i < cols; i++) {
            r[i] = (float) (rnd.nextGaussian() * sigma);
        }
        if (outlier) {
            r[rnd.nextInt(cols)] *= 6; // one outlier per row, as in real attention matrices
        }
        return r;
    }

    private static float[] filled(int cols, float v) {
        float[] r = new float[cols];
        java.util.Arrays.fill(r, v);
        return r;
    }

    /** The usual mixed set of rows: random, outliers, zero, constant, a spike, one sign, huge and tiny values. */
    private static float[][] mixed(long seed, int cols) {
        Random rnd = new Random(seed);
        List<float[]> rows = new ArrayList<>();
        for (int i = 0; i < 4; i++) {
            rows.add(gauss(rnd, cols, 0.02, true));
        }
        rows.add(gauss(rnd, cols, 1.0, false));
        rows.add(filled(cols, 0f));
        rows.add(filled(cols, 0.5f));
        float[] spike = new float[cols];
        spike[cols / 3] = 1f;
        rows.add(spike);
        float[] neg = gauss(rnd, cols, 0.1, false);
        for (int i = 0; i < cols; i++) {
            neg[i] = -Math.abs(neg[i]);
        }
        rows.add(neg);
        float[] pos = gauss(rnd, cols, 0.1, false);
        for (int i = 0; i < cols; i++) {
            pos[i] = Math.abs(pos[i]) + 0.3f;
        }
        rows.add(pos);
        float[] huge = gauss(rnd, cols, 3e4, true);
        rows.add(huge);
        float[] tiny = gauss(rnd, cols, 1e-6, false);
        rows.add(tiny);
        float[] ramp = new float[cols];
        for (int i = 0; i < cols; i++) {
            ramp[i] = (i - cols / 2) * 0.01f;
        }
        rows.add(ramp);
        return rows.toArray(new float[0][]);
    }

    /** Q8_0 rounding of exact halves: d = 127/127 = 1, id = 1, so x * id is exactly k + 0.5 (Math.round rounds up). */
    private static float[][] q8Ties() {
        float[] r = new float[64];
        float[] vals = {127f, 2.5f, -2.5f, 0.5f, -0.5f, 1.5f, -1.5f, 3.5f, -3.5f, 4.5f, -4.5f, 100.5f, -100.5f, 126.5f, -126.5f,
                0.49999997f, -0.49999997f, 63.5f, -63.5f, 0f, 1f, -1f, 2f, -2f, 5.5f, -5.5f, 6.5f, -6.5f, 7.5f, -7.5f, 8.5f, -8.5f};
        System.arraycopy(vals, 0, r, 0, 32);
        // second block: amax -127.0 so d = 1 again, halves of the other sign pattern
        r[32] = -127f;
        for (int i = 1; i < 32; i++) {
            r[32 + i] = vals[i] * -1f;
        }
        return new float[][]{r};
    }

    /** Q4_0 values on the grid of a block with d = 0.25 (max -2.0 -> -8) plus values at and beyond the clip. */
    private static float[][] q4Grid() {
        float[] r = new float[64];
        for (int i = 0; i < 32; i++) {
            r[i] = (i % 16 - 8) * 0.25f; // -2 .. 1.75
        }
        r[0] = -2f;
        for (int i = 0; i < 32; i++) {
            r[32 + i] = (i % 17 - 8) * 0.125f + (i == 5 ? 0.0625f : 0f); // includes a value on a tie
        }
        r[32] = -1f; // the largest magnitude
        return new float[][]{r};
    }

    /** Rows on the Q2_K grid (Q2KCheck.exactRoundTrip). */
    private static float[][] q2Grid(int cols) {
        Random rnd = new Random(7);
        int rows = 4;
        float[][] src = new float[rows][cols];
        for (int r = 0; r < rows; r++) {
            for (int sb = 0; sb * Q2K.BLOCK < cols; sb++) {
                float d = f16(0.0005f + 0.004f * rnd.nextFloat());
                float dmin = f16(0.0005f + 0.004f * rnd.nextFloat());
                int nsub = Math.min(Q2K.BLOCK, cols - sb * Q2K.BLOCK) / Q2K.SUB;
                int[] sc = new int[nsub];
                int[] m = new int[nsub];
                for (int j = 0; j < nsub; j++) {
                    sc[j] = 1 + rnd.nextInt(15);
                    m[j] = rnd.nextInt(16);
                }
                sc[rnd.nextInt(nsub)] = 15;
                m[rnd.nextInt(nsub)] = 15;
                for (int j = 0; j < nsub; j++) {
                    for (int l = 0; l < Q2K.SUB; l++) {
                        int q = l == 0 ? 0 : l == 1 ? 3 : rnd.nextInt(4);
                        src[r][sb * Q2K.BLOCK + j * Q2K.SUB + l] = d * sc[j] * q - dmin * m[j];
                    }
                }
            }
        }
        return src;
    }

    /** Rows on the Q6_K grid (Q6KCheck.exactRoundTrip). */
    private static float[][] q6Grid(int cols) {
        Random rnd = new Random(7);
        int rows = 4;
        float[][] src = new float[rows][cols];
        for (int r = 0; r < rows; r++) {
            for (int sb = 0; sb * Q6K.BLOCK < cols; sb++) {
                float d0 = f16(0.0002f + 0.002f * rnd.nextFloat());
                int nsub = Math.min(Q6K.BLOCK, cols - sb * Q6K.BLOCK) / Q6K.SUB;
                int[] k = new int[nsub];
                for (int j = 0; j < nsub; j++) {
                    k[j] = 1 + rnd.nextInt(127);
                }
                k[rnd.nextInt(nsub)] = 128;
                for (int j = 0; j < nsub; j++) {
                    int minusAt = rnd.nextInt(Q6K.SUB);
                    for (int l = 0; l < Q6K.SUB; l++) {
                        int q = l == minusAt ? -32 : l == (minusAt + 1) % Q6K.SUB ? 31 : rnd.nextInt(64) - 32;
                        src[r][sb * Q6K.BLOCK + j * Q6K.SUB + l] = d0 * k[j] * q;
                    }
                }
            }
        }
        return src;
    }

    private static float f16(float v) {
        return Float.float16ToFloat(Float.floatToFloat16(v));
    }

    private static void quant(Path out) throws Exception {
        Files.createDirectories(out);
        quantCase(out, "q4_0-mixed", QType.Q4_0, mixed(1, 128), false);
        quantCase(out, "q4_0-grid", QType.Q4_0, q4Grid(), false);
        quantCase(out, "q8_0-mixed", QType.Q8_0, mixed(2, 128), false);
        quantCase(out, "q8_0-ties", QType.Q8_0, q8Ties(), false);
        quantCase(out, "q2_k-mixed-1024", QType.Q2_K, mixed(3, 1024), true);
        quantCase(out, "q2_k-mixed-320", QType.Q2_K, mixed(4, 320), true);
        quantCase(out, "q2_k-grid-1024", QType.Q2_K, q2Grid(1024), true);
        quantCase(out, "q2_k-grid-320", QType.Q2_K, q2Grid(320), true);
        quantCase(out, "q6_k-mixed-1024", QType.Q6_K, mixed(5, 1024), true);
        quantCase(out, "q6_k-mixed-320", QType.Q6_K, mixed(6, 320), true);
        quantCase(out, "q6_k-grid-1024", QType.Q6_K, q6Grid(1024), true);
        quantCase(out, "q6_k-grid-320", QType.Q6_K, q6Grid(320), true);
        Files.writeString(out.resolve("index.json"), "{\n" + String.join(",\n", index) + "\n}\n");
    }

    private static void quantCase(Path out, String name, QType type, float[][] src, boolean dots) throws Exception {
        int rows = src.length;
        int cols = src[0].length;
        try (Arena a = Arena.ofShared()) {
            QTensor t = QTensor.quantize(a, type, rows, cols, (r, dst) -> System.arraycopy(src[r], 0, dst, 0, cols));
            long used = t.scalesOffset + (long) rows * t.blocksPerRow() * type.scaleBytes;
            byte[] q = t.data.asSlice(0, used).toArray(ValueLayout.JAVA_BYTE);
            float[] deq = new float[rows * cols];
            float[] row = new float[cols];
            for (int r = 0; r < rows; r++) {
                t.dequantizeRow(r, row, 0);
                System.arraycopy(row, 0, deq, r * cols, cols);
            }
            float[] in = new float[rows * cols];
            for (int r = 0; r < rows; r++) {
                System.arraycopy(src[r], 0, in, r * cols, cols);
            }
            Files.write(out.resolve(name + ".in.f32"), f32(in));
            Files.write(out.resolve(name + ".q"), q);
            Files.write(out.resolve(name + ".deq.f32"), f32(deq));
            StringBuilder sb = new StringBuilder();
            sb.append(" \"").append(name).append("\": {\"type\": \"").append(type.name()).append("\", \"rows\": ").append(rows)
                    .append(", \"cols\": ").append(cols).append(", \"q_bytes\": ").append(used)
                    .append(", \"scales_offset\": ").append(t.scalesOffset)
                    .append(", \"byte_size\": ").append(t.byteSize())
                    .append(", \"row_offset_1\": ").append(t.rowOffset(1));
            if (dots) {
                Random rnd = new Random(99);
                float[] x = new float[cols];
                for (int i = 0; i < cols; i++) {
                    x[i] = rnd.nextFloat() * 2 - 1;
                }
                Files.write(out.resolve(name + ".x.f32"), f32(x));
                sb.append(", \"dot_bits\": [");
                for (int r = 0; r < rows; r++) {
                    float d = type == QType.Q2_K ? Q2K.dotRow(t.data, t.rowOffset(r), cols, x, 0)
                            : Q6K.dotRow(t.data, t.rowOffset(r), cols, x, 0);
                    sb.append(r == 0 ? "" : ", ").append(Float.floatToRawIntBits(d) & 0xFFFFFFFFL);
                }
                sb.append("]");
            }
            sb.append("}");
            index.add(sb.toString());
        }
    }

    private static byte[] f32(float[] v) {
        ByteBuffer b = ByteBuffer.allocate(4 * v.length).order(ByteOrder.LITTLE_ENDIAN);
        for (float f : v) {
            b.putFloat(f);
        }
        return b.array();
    }

    // ------------------------------------------------------------------ dequantizers against the Python oracle

    private static void checkDequant(Path dir) throws Exception {
        int bad = 0;
        int n = 0;
        for (String line : Files.readAllLines(dir.resolve("index.tsv"))) {
            String[] f = line.split("\t");
            String name = f[0];
            String type = f[1];
            int rows = Integer.parseInt(f[2]);
            int cols = Integer.parseInt(f[3]);
            QType qt = switch (type) {
                case "Q4_0" -> QType.Q4_0G;
                case "Q8_0" -> QType.Q8_0G;
                case "F32" -> null;
                default -> QType.valueOf(type);
            };
            if (qt == null) {
                continue;
            }
            byte[] bin = Files.readAllBytes(dir.resolve(name + ".bin"));
            MemorySegment seg = Arena.ofAuto().allocate(bin.length);
            MemorySegment.copy(bin, 0, seg, ValueLayout.JAVA_BYTE, 0, bin.length);
            QTensor t = QTensor.mapped(qt, rows, cols, seg);
            ByteBuffer want = ByteBuffer.wrap(Files.readAllBytes(dir.resolve(name + ".f32"))).order(ByteOrder.LITTLE_ENDIAN);
            float[] row = new float[cols];
            int diffs = 0;
            for (int r = 0; r < rows; r++) {
                t.dequantizeRow(r, row, 0);
                for (int i = 0; i < cols; i++) {
                    if (Float.floatToRawIntBits(row[i]) != Float.floatToRawIntBits(want.getFloat(4 * (r * cols + i)))) {
                        diffs++;
                    }
                }
            }
            n++;
            bad += diffs;
            System.out.println((diffs == 0 ? "ok   " : "FAIL ") + name + " (" + type + ")" + (diffs == 0 ? "" : ": " + diffs + " elements differ"));
        }
        System.out.println(n + " cases, " + bad + " differing elements");
        if (bad > 0) {
            System.exit(1);
        }
    }
}
