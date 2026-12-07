"""
@file    build.py
         Builds the blog post "From JAX to JavaScript" (people site, jax-to-javascript/) from the measured numbers
         below, with the people-site blog stylesheet. Rerun after a number changes.
         Usage: python3 build.py <style.html> <icon.html> <out index.html>
@author  Dan Desjardins, with Claude
@date    2026-12-07
"""
import sys

STYLE, ICON, OUT = (open(sys.argv[1]).read(), open(sys.argv[2]).read(), sys.argv[3])

# measured 2026-12-07 on one AWS g4dn T4 machine, one supernova at 128 px, end to end with compiling
TIMES = [("JAX on 8 CPU cores", 54.3 * 60, "54.3 min", "ref"),
         ("JAX on the T4 GPU (CUDA)", 365.6, "6.1 min", "ref"),
         ("jax-js on DCP, fresh worker", 117.1, "1.95 min", "series"),
         ("jax-js on DCP, warm worker", 62.3, "1.04 min", "series")]
OPS = [("log", 4590, 1), ("sin, cos", 700, 1), ("pow", 409, 0), ("erf_inv", 48, 3), ("exp", 47, 1), ("atan2", 22, 1),
       ("logistic", 9, 1)]


def hbar_svg(rows, title_w=210, width=700, row_h=34, log=False):
    import math
    vmax = max(r[1] for r in rows)
    bw = width - title_w - 90
    out = [f'<svg class="chart" viewBox="0 0 {width} {len(rows) * row_h + 6}" role="img">']
    for i, (lab, v, disp, cls) in enumerate(rows):
        y = i * row_h + 4
        if log:
            lo = math.log10(0.5)
            w = bw * (math.log10(v) - lo) / (math.log10(vmax) - lo)
        else:
            w = bw * v / vmax
        color = "var(--series)" if cls == "series" else "var(--ref)"
        out.append(f'<text class="lbl" x="0" y="{y + 17}">{lab}</text>')
        out.append(f'<rect x="{title_w}" y="{y + 4}" width="{max(w, 2):.1f}" height="18" rx="3" fill="{color}"/>')
        out.append(f'<text x="{title_w + w + 8:.1f}" y="{y + 17}">{disp}</text>')
    out.append('</svg>')
    return "\n".join(out)


def ops_svg(width=700, row_h=40, title_w=90):
    import math
    bw = width - title_w - 70
    lo, hi = math.log10(0.5), math.log10(5000)
    out = [f'<svg class="chart" viewBox="0 0 {width} {len(OPS) * row_h + 4}" role="img">']
    for i, (op, before, after) in enumerate(OPS):
        y = i * row_h + 2
        wb = bw * (math.log10(before) - lo) / (hi - lo)
        wa = bw * (math.log10(after) - lo) / (hi - lo) if after else 2.0
        out.append(f'<text class="lbl" x="0" y="{y + 20}">{op}</text>')
        out.append(f'<rect x="{title_w}" y="{y + 3}" width="{wb:.1f}" height="14" rx="3" fill="var(--ref)"/>')
        out.append(f'<text x="{title_w + wb + 8:.1f}" y="{y + 14}">{before:,}</text>')
        out.append(f'<rect x="{title_w}" y="{y + 20}" width="{wa:.1f}" height="14" rx="3" fill="var(--series)"/>')
        out.append(f'<text x="{title_w + wa + 8:.1f}" y="{y + 31}">{after}</text>')
    out.append('</svg>')
    return "\n".join(out)


SEEDS = [(1, "227330.8 / 218518.4", "227330.8 / 218518.4", "5.1e-6 / 3.1e-6"),
         (2, "232494.3 / 228615.3", "232494.3 / 228615.4", "3.0e-6 / 1.2e-5"),
         (3, "228584.9 / 229210.5", "228584.9 / 229210.6", "6.2e-6 / 7.1e-6"),
         (4, "210022.9 / 218942.6", "210022.9 / 218942.6", "2.1e-6 / 2.7e-6"),
         (5, "226777.0 / 220703.3", "226777.0 / 220703.3", "4.3e-6 / 3.9e-6"),
         (6, "213368.2 / 213884.1", "213368.2 / 213884.2", "4.4e-6 / 2.9e-6")]
seed_rows = "\n".join(f"<tr><td>{s}</td><td class=\"n\">{a}</td><td class=\"n\">{b}</td><td class=\"n\">{c}</td></tr>"
                      for s, a, b, c in SEEDS)

TITLE = "From JAX to JavaScript: a supernova sampler on DCP"
DEK = ("We moved a JAX research code to JavaScript and WebGPU in a day, mostly by machine, proved it gives the "
       "same answer, and ran it on DCP: 3x faster than JAX on the same GPU.")

html = f"""<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <meta property="og:title" content="{TITLE}" />
    <meta property="og:description" content="{DEK}" />
    <meta property="og:url" content="https://people.distributive.network/dandesjardins/jax-to-javascript/" />
    <meta property="og:type" content="article" />
    <meta property="og:image" content="https://people.distributive.network/dandesjardins/jax-to-javascript/og.png" />
    <meta property="og:image:width" content="1200" />
    <meta property="og:image:height" content="627" />
    <meta property="og:image:alt" content="A supernova on the arm of a spiral galaxy, with the run's numbers: 54 min to 2 min, 8.9 GB to 1.3 GB, same answer" />
    <meta name="twitter:card" content="summary_large_image" />
    <meta name="twitter:image" content="https://people.distributive.network/dandesjardins/jax-to-javascript/og.png" />
    <title>{TITLE}</title>
    {ICON}
    <meta name="description" content="{DEK}" />
    {STYLE}
    <script defer src="https://dcp.network/analytics/a.js" data-site="dandesjardins"></script>
  </head>
  <body>
    <a class="back" href="../">&larr; Dan Desjardins</a>

    <div class="logos" aria-hidden="true">
      <div class="logo square"><img src="../jax-js-webgpu/logos/dcp.svg" alt="" /><span>DCP</span></div>
      <span class="plus">+</span>
      <div class="logo"><img src="../jax-js-webgpu/logos/jax-js.svg" alt="" /></div>
      <span class="plus">+</span>
      <div class="logo square"><img src="../jax-js-webgpu/logos/webgpu.svg" alt="" /><span>WebGPU</span></div>
    </div>

    <h1>{TITLE}</h1>
    <p class="dek">{DEK}</p>
    <p class="byline">Dan Desjardins &middot; December 2026 &middot; a CanDIAPL case study</p>
    <img src="og.png" srcset="og.png 1200w, hero.png 2400w" sizes="(max-width: 760px) 100vw, 720px" width="1200" height="627"
      alt="A supernova on the arm of a spiral galaxy, with its light curve and the run's numbers"
      style="display:block;width:100%;height:auto;border-radius:12px;margin:8px 0 28px" />

    <p>
      Last month we asked Canadian astronomers in the CanDIAPL program to tell us about workloads that split into many
      independent pieces. One submission stood out: <a href="https://github.com/ConnorStoneAstro/novamac" target="_blank"
      rel="noopener">novamac</a>, a sampler that infers a supernova's light curve and its host galaxy together, for the
      Rubin Observatory's LSST survey. It is written in JAX, uses a diffusion model as its prior, and needs about a GPU-hour
      per supernova. LSST will find on the order of 100,000 of them.
    </p>
    <p>
      Each supernova is independent, which is exactly the shape of work DCP is built for. The catch is the language. DCP
      workers run JavaScript and WebAssembly in a sandbox, on whatever machines are idle, and JAX is Python on top of
      Google's XLA compiler. This post is about how we crossed that gap: without rewriting the science, without trusting
      anything we had not measured, and with Claude doing most of the typing. The code is on
      <a href="https://github.com/dan-distributive/novamac-dcp" target="_blank" rel="noopener">GitHub</a>.
    </p>

    <div class="stats">
      <div class="stat"><div class="v">Same answer</div><div class="l">final log densities equal JAX's to print precision</div></div>
      <div class="stat"><div class="v">3x faster</div><div class="l">than JAX on the same GPU, one supernova end to end</div></div>
      <div class="stat"><div class="v">8.9 to 1.3 GB</div><div class="l">GPU memory per run, after fixes to jax-js</div></div>
      <div class="stat"><div class="v">4 in 4 min</div><div class="l">supernovae on two DCP GPU workers</div></div>
    </div>

    <h2>Translate the kernels, do not port them</h2>
    <p>
      The first instinct is to rewrite the model in JavaScript. We did not, because the measurements said we did not
      have to. A tracer that wraps <code>jax.jit</code> while the real workload runs showed that more than 90% of the time
      is spent in 13 compiled functions, and that JAX had already done the hard part: each compiled function is a
      <i>jaxpr</i>, a flat list of primitive operations with every derivative already expanded. Machine translation of
      that list is a much smaller problem than a port.
    </p>
    <p>
      <a href="https://jax-js.com/" target="_blank" rel="noopener">jax-js</a> is a JavaScript reimplementation of JAX's
      core that compiles to WebGPU shaders and WebAssembly. So the pipeline became:
    </p>
    <ol>
      <li><b>Trace</b> every compiled function the real run calls, with its real inputs and outputs.</li>
      <li><b>Normalise</b> the jaxprs: lower JAX's newer wrapper primitives into 75 plain ones and write each kernel as
        JSON plus a blob of weights.</li>
      <li><b>Interpret</b> the JSON on jax-js, one rule per primitive. Run under <code>jax.jit</code>, jax-js traces the
        interpreter and fuses the result into its own GPU kernels, so there is no generated code to maintain.</li>
      <li><b>Port the loop</b>: the 330 lines of Python that call the kernels (the sampler's chunk loop, step-size
        adaptation, annealing) were ported to JavaScript, the one part written by hand.</li>
      <li><b>Pack</b> for DCP: the kernels repeated the diffusion model's weights 17 times, so they are stored once, and
        each supernova's data turns out to be a simple function of its starting state.</li>
    </ol>
    <p>
      The hand-written loop is where a port usually goes wrong silently, so we built a replay harness for it. It records
      the Python run (every kernel call, in order, with inputs and outputs), feeds the recorded outputs to the JavaScript
      loop, and checks that the loop asks for the same kernels, in the same order, with the same inputs. The port passed
      64 of 64 calls. Replay turns "looks right" into a pass or fail per call.
    </p>

    <h2>Parity: the same answer, measured</h2>
    <p>
      For our earlier galaxy-fitting port (3KIDNAS) we matched a Fortran pipeline bit for bit. Two
      different compilers will not agree bit for bit on GPU maths, so here the bar is layered: per kernel, a measured error
      against JAX with no decision ever going the other way; for whole runs, the same final state.
    </p>
    <p>
      The method is the same as before. Python's exact inputs are forced into every kernel call, so maths errors are
      measured without trajectories drifting apart. Errors are counted in float32 steps (ULPs) against JAX and against a
      float64 reference, which says which side is wrong. And each equation of a kernel can be run alone with XLA's own
      inputs, to find the one operation at fault.
    </p>
    <figure>
      <div class="chart-title">Transcendental functions: error at the 99th percentile</div>
      <div class="chart-sub">ULPs against float64 truth, 1 million inputs each, WebAssembly. Grey: jax-js built-ins. Green: our replacements. Log scale.</div>
      {ops_svg()}
    </figure>
    <p>
      That chart was the first finding: jax-js's own <code>log</code> was off by thousands of ULPs at the tail. XLA uses
      the classic Cephes algorithms, so we wrote those from plain jax-js operations and they now run on both WebAssembly
      and WebGPU. <code>exp</code> is 98% bit-identical to XLA's. Four more findings came from reading outputs rather than
      documentation:
    </p>
    <ul>
      <li>XLA sums a long last axis in 8 strided lanes followed by a halving tree, and other axes in order. Doing the
        same makes the sums in the likelihood bit-exact on WebAssembly.</li>
      <li>XLA fuses multiply-adds and flushes tiny (subnormal) numbers to zero. Emulating both on WebAssembly made
        <code>pow</code>, the convolutions and the complex products bit-exact too. The fused order depends on the CPU
        that ran JAX (Intel and Apple differ), so the port picks one.</li>
      <li>Apple's GPU compiler re-associates floating-point arithmetic inside fused shaders, which breaks the usual
        trick for accurate sine and cosine. The exact steps now use integer arithmetic, which no compiler re-associates.</li>
      <li>A cache in our own jax-js patches hashed 0, 1e38 and the float32 maximum alike, so a kernel could read a
        constant as 0. Per-equation attribution found it; jax-js 0.1.35 fixed it.</li>
    </ul>
    <p>The result, end to end, for six supernovae at 32 px on a T4 GPU (data seed and sampler seed both set to the seed):</p>
    <figure>
      <div class="chart-title">Final log density per chain, JAX against jax-js</div>
      <table>
        <thead><tr><th>Seed</th><th>JAX</th><th>jax-js</th><th>max |position difference| / spread</th></tr></thead>
        <tbody>{seed_rows}</tbody>
      </table>
      <figcaption>Every chain agrees to 0.1 in a log density of about 220,000, with final positions within about one
        hundred-thousandth of each chain's spread. At 128 px, one supernova: 296251.0 / 252638.1 against JAX's
        296251.3 / 252638.0.</figcaption>
    </figure>

    <h2>Performance: 3x faster than JAX on the same GPU</h2>
    <figure>
      <div class="chart-title">One supernova at 128 px, end to end, compiling included</div>
      <div class="chart-sub">One AWS g4dn machine with an NVIDIA T4. Grey: JAX 0.12.1. Green: jax-js 0.1.37 inside a DCP worker's sandbox.</div>
      {hbar_svg([(a, b, c, d) for a, b, c, d in TIMES], title_w=220)}
    </figure>
    <p>
      We did not set out to beat JAX, and XLA's kernels are very good. Both timings include compiling, which matters in a
      run this short, and we have not yet split JAX's time into compiling and computing, so read the 3x as end to end for
      this workload, not as a statement about kernels. Every speed-up below was kept only if the outputs stayed
      bit-identical on the real kernels:
    </p>
    <ul>
      <li>jax-js rewrote the whole fused expression tree once per equation while compiling; skipping the rewrites that
        change nothing cut the main loop from 120 to 80 seconds.</li>
      <li>Concurrent requests each compiled the same kernel (11,280 WebAssembly compiles for 744 kernels), and the
        WebAssembly module was instantiated on every call (48,885 times). Fixing both: 14% faster.</li>
      <li>A worker that already ran one supernova keeps its compiled kernels, so the next one takes half the time.</li>
    </ul>

    <h2>Memory: from 8.9 GB to 1.3 GB</h2>
    <p>
      The first full run used 8.9 GB of GPU memory, which rules out every 8 GB laptop, because laptops share memory
      between CPU and GPU. Recording where every live GPU buffer was created found the cause in a few minutes: arrays of
      zeros built inside compiled code became a full GPU buffer for each compiled function and stayed for the whole run,
      2,118 buffers holding only 40 distinct values. jax-js 0.1.37 shares one read-only buffer per distinct constant. GPU
      memory fell to 1.3 GB, with the same speed and results byte-identical to the previous version. The same fix helps
      every jax-js job on DCP, including AI fine-tuning.
    </p>

    <h2>Running it on DCP</h2>
    <p>
      The client side records each supernova's setup (about two minutes of Python) and packs its starting state, 0.4 MB.
      A data server inside the network serves the shared pack (60 MB of kernels and weights) and the states. Each slice is
      one supernova:
    </p>
    <pre><code>const job = compute.for(supernovae, novamacWork, [{{ base: `${{server}}/pack` }}]);
job.computeGroups = [{{ attachKey, attachSecret }}];
job.requires(['./jax-js-dcp', './ir-run', './chunk-loop', './setup-tail', './accurate-math', ...]);
job.requirements.environment = {{ webgpu: true }};
const results = await job.exec();</code></pre>
    <p>
      Inside the sandbox the work function fetches the pack and its supernova's state, runs the rest of the setup and
      the whole sampler on WebGPU, and returns the posterior samples (2 MB). We ran four supernovae on two AWS T4 workers
      in our own compute group: 4 minutes 19 seconds from the first slice to the last result, and the supernova with a
      JAX reference matched it to print precision. The rehearsal harness that runs the work function the way a worker
      does still missed one thing: a module that read <code>process.env</code>, which a sandbox does not have. The first
      job failed on it in seconds; the harness now hides <code>process</code> from every module too.
    </p>

    <h2>The clock: 11 hours</h2>
    <p>From the first look at the submission to the DCP job, on 7 December 2026 (times EST):</p>
    <table>
      <tbody>
        <tr><td class="n">01:04</td><td>First prompt: "one looks like it uses jax"</td></tr>
        <tr><td class="n">01:42</td><td>Dependency taxonomy, coverage map against jax-js, research and a revised plan</td></tr>
        <tr><td class="n">02:00</td><td>The diffusion model's energy and gradient match JAX on WebGPU</td></tr>
        <tr><td class="n">03:12</td><td>The whole sampler runs on jax-js and matches Python (16 px)</td></tr>
        <tr><td class="n">09:20</td><td>128 px end to end on a T4 matches Python (after a 2 h 40 min pause and parity work)</td></tr>
        <tr><td class="n">09:53</td><td>Six seeds match Python, chain by chain</td></tr>
        <tr><td class="n">11:14</td><td>jax-js 0.1.37 published: GPU memory 8.9 to 1.3 GB</td></tr>
        <tr><td class="n">12:26</td><td>DCP job done: four supernovae, JAX's answer</td></tr>
      </tbody>
    </table>
    <p>
      That is 11 hours 22 minutes of wall clock, about 8 hours 40 minutes of it working, with one person directing.
      Everything is in the <a href="https://github.com/dan-distributive/novamac-dcp" target="_blank" rel="noopener">repository</a>,
      including the running case-study log and the parity ledger.
    </p>

    <h2>How Claude was used</h2>
    <p>
      The whole onboarding, from reading the submission to the DCP job, took about a day of Claude Code sessions, with me
      setting direction and checking results. Most of what Claude wrote is tooling, not port: the tracer and normaliser,
      the interpreter, the replay harness, bisectors that find the first wrong equation and shrink it to a minimal
      reproduction, per-equation error attribution, a float64 reference interpreter, a pack builder and a DCP rehearsal
      harness. Those carry over to the next JAX code. It also kept a ledger: every claim about parity has a command that
      reproduces it, and claims that turned out wrong are struck through, not deleted.
    </p>
    <p>
      Two habits mattered more than any single tool. Measure before porting: the trace showed that the kernels never
      needed rewriting. And ask the data: the hardest jax-js bug resisted four plausible fixes until Claude searched each
      wrong output for where its value came from, which named the faulty padding in one step.
    </p>

    <h2>What we learned</h2>
    <ul>
      <li>JAX's compiled functions are a good interchange format. Translating jaxprs is far less work than porting a
        model, and keeps the science code untouched.</li>
      <li>"Same answer" needs a definition and a ledger. Per-kernel errors with forced inputs, a float64 referee, and
        whole-run final states each catch different things.</li>
      <li>GPU compilers re-associate floating-point maths. Anything that depends on evaluation order needs its exact
        parts in integer arithmetic.</li>
      <li>Most of the speed and memory came from fixing the library, not the application, and every fix now benefits
        every jax-js job on DCP.</li>
      <li>Rehearse the sandbox, including what is missing from it.</li>
    </ul>

    <h2>What's next</h2>
    <p>
      Confirm the production configuration of the prior and the sampler with the novamac author (we used the fast
      profile); compare posteriors over many supernovae rather than final states; trim host memory so one supernova fits
      an 8 GB school laptop; close the last parity items (the FFT's order, and how XLA orders convolutions and
      long sums on Intel CPUs); compare posteriors rather than trajectories, because over a long run float32 noise
      eventually tips a near-tie accept decision (one 32 px chain on WebAssembly does, at an accept probability of 0.95); and then scale to a real catalogue, one slice per supernova, on whatever GPUs
      and laptops are idle.
    </p>

    <footer>
      Built on <a href="https://dcp.dev/" target="_blank" rel="noopener">DCP</a> by Distributive, with
      <a href="https://jax-js.com/" target="_blank" rel="noopener">jax-js</a> and JAX. novamac is by its authors; the
      configuration used here is our assumption of a production setup. Measurements from 7 December 2026.
      Code: <a href="https://github.com/dan-distributive/novamac-dcp" target="_blank" rel="noopener">GitHub</a>.
      Getting started with DCP jobs: <a href="https://docs.dcp.dev/tutorials/node/index.html#examples" target="_blank" rel="noopener">docs.dcp.dev</a>.
      Related: <a href="../jax-js-webgpu/">Fine-tuning an LLM in a web sandbox</a> &middot;
      <a href="../candiapl/">CanDIAPL use cases</a>.
    </footer>
  </body>
</html>
"""
open(OUT, "w").write(html)
print("wrote", OUT, len(html))
