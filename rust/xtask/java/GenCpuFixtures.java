package org.robomiri.jllm.cpu;

import org.robomiri.jllm.model.QTensor;
import org.robomiri.jllm.model.QType;

import java.io.*;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.*;
import java.nio.file.*;
import java.util.*;

/** Generates rust/fixtures/cpu/*: Java outputs of the CPU kernels (compiled with Java 21 in the scratchpad). */
public class GenCpuFixtures {
    static ByteArrayOutputStream cur;
    static DataOutputStream out;

    static void begin() { cur = new ByteArrayOutputStream(); out = new DataOutputStream(cur); }
    static void blob(String name, byte[] b) throws IOException {
        byte[] n = name.getBytes("UTF-8");
        out.writeInt(Integer.reverseBytes(n.length)); out.write(n);
        out.writeInt(Integer.reverseBytes(b.length)); out.write(b);
    }
    static byte[] f32(float[] a) { ByteBuffer bb = ByteBuffer.allocate(a.length * 4).order(ByteOrder.LITTLE_ENDIAN); for (float f : a) bb.putInt(Float.floatToRawIntBits(f)); return bb.array(); }
    static byte[] i32(int[] a) { ByteBuffer bb = ByteBuffer.allocate(a.length * 4).order(ByteOrder.LITTLE_ENDIAN); for (int f : a) bb.putInt(f); return bb.array(); }
    static byte[] i8(byte[] a) { return a; }
    static void end(Path p) throws IOException { Files.write(p, cur.toByteArray()); System.out.println(p + " " + cur.size()); }

    static float javaInt8(QTensor t, int r, short[] xq, float[] xs, int[] sums) {
        if (KQuantKernels.supports(t)) return KQuantKernels.dotRow(t, r, xq, xs, sums, 0);
        if (GgufInt8Kernels.supports(t)) return GgufInt8Kernels.dotRow(t, r, xq, xs, sums, 0);
        return Int8Kernels.dotRow(t, r, xq, xs, 0);
    }

    public static void main(String[] a) throws Exception {
        Path dir = Path.of(a[0]);
        Files.createDirectories(dir);
        Random rnd = new Random(2024);

        // 1. the activation quantizer (natural order) and the block sums
        begin();
        int n = 2048;
        float[] x = new float[n];
        for (int i = 0; i < n; i++) x[i] = (float) rnd.nextGaussian() * (i < 1024 ? 1f : 37f);
        for (int i = 0; i < 32; i++) x[64 + i] = 0f;          // an all-zero block
        x[100] = 0.5f * 127f / 127f; x[130] = -1e-3f; x[200] = 3e4f;
        short[] xq = new short[n]; float[] xs = new float[n / 32]; int[] sums = new int[n / 32];
        Int8Kernels.quantize(x, 0, n, xq, xs);
        KQuantKernels.blockSums(xq, n, sums);
        byte[] qn = new byte[n];
        for (int b = 0; b < n / 32; b++) for (int j = 0; j < 32; j++) qn[b * 32 + j] = (byte) xq[b * 32 + Int8Kernels.permutedIndex(j)];
        blob("x", f32(x)); blob("q", qn); blob("d", f32(xs)); blob("s", i32(sums));
        end(dir.resolve("quantize.bin"));

        // 2. per type
        String[] names = {"Q4_0", "Q8_0", "Q4_K", "Q5_K", "Q2_K", "Q6_K", "Q4_1", "Q5_0", "Q5_1", "Q3_K", "IQ4_NL", "IQ4_XS", "MXFP4"};
        QType[] types = {QType.Q4_0G, QType.Q8_0G, QType.Q4_K, QType.Q5_K, QType.Q2_K, QType.Q6_K, QType.Q4_1, QType.Q5_0,
                QType.Q5_1, QType.Q3_K, QType.IQ4_NL, QType.IQ4_XS, QType.MXFP4};
        int rows = 4, cols = 512;
        float[] xv = new float[cols];
        for (int i = 0; i < cols; i++) xv[i] = (float) (rnd.nextDouble() * 2 - 1);
        short[] vq = new short[cols]; float[] vs = new float[cols / 32]; int[] vsum = new int[cols / 32];
        Int8Kernels.quantize(xv, 0, cols, vq, vs); KQuantKernels.blockSums(vq, cols, vsum);
        try (Arena arena = Arena.ofShared()) {
            List<String> all = new ArrayList<>();
            List<QTensor> ts = new ArrayList<>();
            for (int i = 0; i < names.length; i++) {
                byte[] blocks = Files.readAllBytes(Path.of("/home/user/jllm-serve/src/test/resources/gguf/" + names[i] + ".blocks"));
                MemorySegment seg = arena.allocate(blocks.length + 2, 1).asSlice(1, blocks.length);
                MemorySegment.copy(blocks, 0, seg, ValueLayout.JAVA_BYTE, 0, blocks.length);
                ts.add(QTensor.mapped(types[i], rows, cols, seg));
                all.add(names[i] + (types[i] == QType.Q4_0G || types[i] == QType.Q8_0G ? "G" : ""));
                Files.write(dir.resolve("gguf-" + names[i] + ".blocks"), blocks);
            }
            // the engine layout Q4_0 / Q8_0: random rows quantized by the engine
            for (QType et : new QType[]{QType.Q4_0, QType.Q8_0}) {
                Random r = new Random(7);
                QTensor t = QTensor.quantize(arena, et, rows, cols, (row, dst) -> { for (int i = 0; i < dst.length; i++) dst[i] = (float) r.nextGaussian() * 0.3f; });
                ts.add(t); all.add(et.name());
                // only the used part (blocks + scales), not the 16 KiB page padding
                long used = t.scalesOffset + (long) rows * (cols / 32) * 4;
                Files.write(dir.resolve("engine-" + et.name() + ".blocks"), t.data.asSlice(0, used).toArray(ValueLayout.JAVA_BYTE));
            }
            begin();
            blob("xv", f32(xv)); blob("vq_nat", natural(vq)); blob("vs", f32(vs));
            for (int i = 0; i < ts.size(); i++) {
                QTensor t = ts.get(i);
                float[] fo = new float[rows], io = new float[rows];
                boolean hasI8 = KQuantKernels.supports(t) || GgufInt8Kernels.supports(t) || t.type == QType.Q4_0 || t.type == QType.Q8_0 || t.type == QType.Q4_0G || t.type == QType.Q8_0G;
                for (int r = 0; r < rows; r++) {
                    fo[r] = VectorKernels.dotRow(t, r, xv, 0);
                    io[r] = hasI8 ? javaInt8(t, r, vq, vs, vsum) : Float.NaN;
                }
                blob(all.get(i) + ".float", f32(fo));
                blob(all.get(i) + ".int8", f32(io));
            }
            end(dir.resolve("kernels.bin"));
        }

        // 3. fast math: exact scalar twin of the vector code
        begin();
        float[] ex = new float[4001], ey = new float[4001], ty = new float[4001];
        for (int i = 0; i < ex.length; i++) { ex[i] = (i - 2000) * 0.05f; ey[i] = VectorKernels.expFast(ex[i]); ty[i] = VectorKernels.tanhFast(ex[i]); }
        float[] more = {-1000f, -88f, -87f, 88f, 89f, 1000f, 0f, -0f, 1e-30f};
        float[] mey = new float[more.length], mty = new float[more.length];
        for (int i = 0; i < more.length; i++) { mey[i] = VectorKernels.expFast(more[i]); mty[i] = VectorKernels.tanhFast(more[i]); }
        blob("ex", f32(ex)); blob("exp", f32(ey)); blob("tanh", f32(ty));
        blob("more", f32(more)); blob("more_exp", f32(mey)); blob("more_tanh", f32(mty));
        // softmaxExp, siluMul, rmsnorm, rope, combine, dot, sumSquares, scale
        float[] sm = new float[77]; for (int i = 0; i < sm.length; i++) sm[i] = (float) rnd.nextGaussian() * 3f;
        float[] sm2 = sm.clone();
        float smax = Float.NEGATIVE_INFINITY; for (float f : sm) smax = Math.max(smax, f);
        float ssum = VectorKernels.softmaxExp(sm2, 0, 77, smax);
        blob("sm_in", f32(sm)); blob("sm_out", f32(sm2)); blob("sm_sum", f32(new float[]{ssum, smax}));
        float[] g = new float[203], u = new float[203], so = new float[203];
        for (int i = 0; i < g.length; i++) { g[i] = (float) rnd.nextGaussian() * 2f; u[i] = (float) rnd.nextGaussian(); }
        VectorKernels.siluMul(g, 0, u, 0, so, 0, 203);
        blob("g", f32(g)); blob("u", f32(u)); blob("silu_out", f32(so));
        float[] cap = new float[45]; for (int i = 0; i < cap.length; i++) cap[i] = (float) rnd.nextGaussian() * 40f;
        float[] cap2 = cap.clone(); VectorKernels.softcapFast(cap2, 0, 45, 30f);
        blob("cap_in", f32(cap)); blob("cap_out", f32(cap2));
        float[] rin = new float[256], rw = new float[256], rout = new float[256];
        for (int i = 0; i < 256; i++) { rin[i] = (float) rnd.nextGaussian(); rw[i] = (float) rnd.nextGaussian(); }
        VectorKernels.rmsnormRow(rin, 0, rout, 0, rw, 256, 1e-6f);
        blob("rms_in", f32(rin)); blob("rms_w", f32(rw)); blob("rms_out", f32(rout));
        float[] rv = new float[128], cs = new float[64], sn = new float[64];
        for (int i = 0; i < 128; i++) rv[i] = (float) rnd.nextGaussian();
        for (int i = 0; i < 64; i++) { cs[i] = (float) Math.cos(i * 0.1); sn[i] = (float) Math.sin(i * 0.1); }
        float[] rv2 = rv.clone(); VectorKernels.rope(rv2, 0, 64, cs, sn, 0);
        blob("rope_in", f32(rv)); blob("cos", f32(cs)); blob("sin", f32(sn)); blob("rope_out", f32(rv2));
        float[] cw = {0.5f, 0.3f, 0.2f}; float[] cd = new float[3 * 50]; for (int i = 0; i < cd.length; i++) cd[i] = (float) rnd.nextGaussian();
        float[] cx = new float[50]; for (int i = 0; i < 50; i++) cx[i] = (float) rnd.nextGaussian();
        float[] cx2 = cx.clone(); VectorKernels.combine(cw, 0, 3, cd, 0, 50, cx2, 0, 50);
        blob("cw", f32(cw)); blob("cd", f32(cd)); blob("cx", f32(cx)); blob("cx_out", f32(cx2));
        float[] da = new float[1000], db = new float[1000];
        for (int i = 0; i < 1000; i++) { da[i] = (float) rnd.nextGaussian(); db[i] = (float) rnd.nextGaussian(); }
        float[] dots = {VectorKernels.dot(da, 0, db, 0, 1000), VectorKernels.dot(da, 0, db, 0, 61), VectorKernels.dot(da, 0, db, 0, 16), VectorKernels.sumSquares(da, 0, 1000)};
        blob("da", f32(da)); blob("db", f32(db)); blob("dots", f32(dots));
        // dot4 / dot4x4 on 4 rows of 64
        float[] w4 = new float[4 * 64]; float[] x4 = new float[4 * 64];
        for (int i = 0; i < w4.length; i++) { w4[i] = (float) rnd.nextGaussian(); x4[i] = (float) rnd.nextGaussian(); }
        float[] o4 = new float[4]; VectorKernels.dot4(w4, 0, 64, x4, 0, o4, 0, false);
        float[] t16 = new float[16]; VectorKernels.dot4x4(w4, 0, 64, x4, 0, 64, 128, 192, t16, 0, 4, 8, 12, false);
        blob("w4", f32(w4)); blob("x4", f32(x4)); blob("dot4", f32(o4)); blob("dot4x4", f32(t16));
        end(dir.resolve("vector.bin"));
        System.out.println("float lanes of the Java machine: " + VectorKernels.describe());
    }

    static byte[] natural(short[] q) {
        byte[] r = new byte[q.length];
        for (int b = 0; b < q.length / 32; b++) for (int j = 0; j < 32; j++) r[b * 32 + j] = (byte) q[b * 32 + Int8Kernels.permutedIndex(j)];
        return r;
    }
}
