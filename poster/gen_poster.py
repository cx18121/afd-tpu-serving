from pathlib import Path

OUT = Path(__file__).resolve().parent / "poster.html"
INK,MUTED,NAVY,RED="#111827","#5b6474","#27324a","#d62728"
A_LT,A_MD,A_DK="#e0ecf4","#aacbe2","#144d75"
E_LT,E_MD,E_DK="#ffeddd","#ffcea3","#a65309"
N_MD="#d6dbe4"
DARK={A_MD:A_DK,E_MD:E_DK,N_MD:NAVY}
LINK="#d9dee6"
FONT='font-family="Helvetica Neue, Arial, sans-serif"'
def T(x,y,s,fs=24,fill=INK,w=False,anchor="middle"):
    return f'<text x="{x}" y="{y}" font-size="{fs}" fill="{fill}" text-anchor="{anchor}"{f' font-weight="{500 if w=="m" else 600}"' if w else ""}>{s}</text>'
def R(x,y,w,h,fill,stroke,rx,sw,dash=None):
    d=f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'
def L(x1,y1,x2,y2,col,sw,dash=None,mk=None):
    d=f' stroke-dasharray="{dash}"' if dash else ""
    m=f' marker-end="url(#{mk})"' if mk else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{sw}" stroke-linecap="butt"{d}{m}/>'
DEFS=('<defs>'
      f'<marker id="an" viewBox="0 0 10 10" markerUnits="userSpaceOnUse" markerWidth="17" markerHeight="17" refX="10" refY="5" orient="auto"><path d="M0,0.5 L10,5 L0,9.5 z" fill="{NAVY}"/></marker>'
      f'<marker id="ar" viewBox="0 0 10 10" markerUnits="userSpaceOnUse" markerWidth="17" markerHeight="17" refX="10" refY="5" orient="auto"><path d="M0,0.5 L10,5 L0,9.5 z" fill="{RED}"/></marker>'
      '</defs>')
def svg(w,h,body): return f'<svg viewBox="3 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" {FONT}>'+DEFS+"".join(body)+'</svg>'
def idle(x,y,w,h,txt="idle"): return [R(x+1,y+1,w-2,h-2,"#ffffff","#aab3c0",3,1.6,"6,5"),T(x+w/2,y+h/2+8,txt,22,MUTED)]
def solid(x,y,w,h,fill,txt,fs=23):
    return [R(x+1,y+1,w-2,h-2,fill,DARK[fill],3,2),T(x+w/2,y+h/2+8,txt,fs,DARK[fill],"m")]
def soft(x,y,w,h,bg,dk,txt,fs=23): return [R(x+1,y+1,w-2,h-2,bg,dk,3,2),T(x+w/2,y+h/2+8,txt,fs,dk,"m")]
def tag(y,word): return T(4,y,word,25,INK,True,"start")

CW,GAP=186,16
def cx(i): return 4+i*(CW+GAP)
b=[]
for i in range(4):
    b+=[R(cx(i),8,CW,92,A_LT,A_DK,4,2),T(cx(i)+CW/2,63,"Attention",26,A_DK,"m")]
for i,rng in enumerate(["1–32","33–64","65–96","97–128"]):
    b+=[R(cx(i),232,CW,92,E_LT,E_DK,4,2),T(cx(i)+CW/2,272,"Experts",26,E_DK,"m"),T(cx(i)+CW/2,304,rng,23,E_DK)]
b+=[L(100,106,100,226,NAVY,4,mk="an"),T(122,170,"all-gather tokens",24,NAVY,True,"start"),
    L(700,226,700,106,NAVY,4,mk="an"),T(678,170,"reduce-scatter outputs",24,NAVY,True,"end")]
b.append(T(400,370,"Repeated in all 48 layers",23,MUTED))
afd=svg(800,384,b)

b=[tag(30,"Before"),T(112,30,"time on one expert chip per layer",23,MUTED,False,"start")]
b+=idle(4,46,360,68,"attention on padding")+solid(372,46,330,68,E_MD,"experts")
b+=[tag(170,"After"),T(98,170,"expert chips skip attention",23,MUTED,False,"start")]+solid(4,186,330,68,E_MD,"experts")
skip=svg(800,262,b)

P=160; W,H=152,62; HW=72
def sx(i): return 150+i*P
def hx(i): return 150+i*P/2
def row(y,label,col): return [T(4,y+H/2+9,label,25,col,True,"start")]
b=[tag(30,"Before"),T(112,30,"one group always waits",23,MUTED,False,"start")]
b+=row(48,"Attention",A_DK)+row(122,"Experts",E_DK)
b+=solid(sx(0),48,W,H,A_MD,"layer 1")+idle(sx(1),48,W,H)+solid(sx(2),48,W,H,A_MD,"layer 2")+idle(sx(3),48,W,H)
b+=idle(sx(0),122,W,H)+solid(sx(1),122,W,H,E_MD,"layer 1")+idle(sx(2),122,W,H)+solid(sx(3),122,W,H,E_MD,"layer 2")
b+=[tag(228,"After"),T(98,228,"half-size micro-batches A and B alternate",23,MUTED,False,"start")]
b+=row(246,"Attention",A_DK)+row(320,"Experts",E_DK)
b+=solid(hx(0),246,HW,H,A_MD,"A, L1",20)+soft(hx(1),246,HW,H,A_LT,A_DK,"B, L1",20)+solid(hx(2),246,HW,H,A_MD,"A, L2",20)+soft(hx(3),246,HW,H,A_LT,A_DK,"B, L2",20)
b+=idle(hx(0),320,HW,H,"")+solid(hx(1),320,HW,H,E_MD,"A, L1",20)+soft(hx(2),320,HW,H,E_LT,E_DK,"B, L1",20)+solid(hx(3),320,HW,H,E_MD,"A, L2",20)+soft(hx(4),320,HW,H,E_LT,E_DK,"B, L2",20)
xe,xb=hx(5)+10,sx(4)-4
b+=[L(xe,351,xb,351,NAVY,3),L(xe,339,xe,363,NAVY,3),L(xb,339,xb,363,NAVY,3),T((xe+xb)/2,330,"time saved",22,NAVY,True)]
pingpong=svg(800,390,b)

S,CH=100,64; TOP,BOT=56,200
def gx(ox,c): return ox+6+c*S
def chips(ox,labels):
    out=[]
    for row_,y in ((0,TOP),(1,BOT)):
        for c in range(4):
            lab=labels[row_][c]; att=lab[0]=="A"; x=gx(ox,c)
            out+=[R(x,y,CH,CH,A_LT if att else E_LT,A_DK if att else E_DK,4,2),T(x+CH/2,y+CH/2+9,lab,25,A_DK if att else E_DK,"m")]
    return out
def links(ox):
    out=[]
    for c in range(4): out.append(L(gx(ox,c)+CH/2,TOP+CH/2,gx(ox,c)+CH/2,BOT+CH/2,LINK,8))
    for y in (TOP+CH/2,BOT+CH/2): out.append(L(gx(ox,0)+CH/2,y,gx(ox,3)+CH/2,y,LINK,8))
    return out
b=[T(4,30,"Before",25,INK,True,"start"),T(112,30,"row order",23,MUTED,False,"start"),
   T(418,30,"After",25,INK,True,"start"),T(504,30,"snake order",23,MUTED,False,"start")]
for ox in (0,412): b+=links(ox)
b+=chips(0,[["A1","A2","A3","A4"],["E1","E2","E3","E4"]])
for c in range(3):
    for y in (TOP+CH/2,BOT+CH/2): b.append(L(gx(0,c)+CH+5,y,gx(0,c+1)-5,y,NAVY,4,mk="an"))
b+=[L(gx(0,3)+4,TOP+CH+6,gx(0,0)+CH-4,BOT-6,RED,3.5,"10,8","ar"),L(gx(0,3)+4,BOT-6,gx(0,0)+CH-4,TOP+CH+6,RED,3.5,"10,8","ar")]
b.append(T(6+150+32,302,"two jumps of 4 hops each",23,RED,True))
b+=chips(412,[["A1","A2","A3","A4"],["E4","E3","E2","E1"]])
for c in range(3):
    b.append(L(gx(412,c)+CH+5,TOP+CH/2,gx(412,c+1)-5,TOP+CH/2,NAVY,4,mk="an"))
    b.append(L(gx(412,c+1)-5,BOT+CH/2,gx(412,c)+CH+5,BOT+CH/2,NAVY,4,mk="an"))
b+=[L(gx(412,3)+CH/2,TOP+CH+5,gx(412,3)+CH/2,BOT-5,NAVY,4,mk="an"),L(gx(412,0)+CH/2,BOT-5,gx(412,0)+CH/2,TOP+CH+5,NAVY,4,mk="an")]
b.append(T(412+6+150+32,302,"every hop is one link",23,NAVY,True))
snake=svg(800,314,b)

b=[tag(30,"Before"),T(112,30,"XLA runs them back to back",23,MUTED,False,"start")]
b+=solid(4,46,440,66,N_MD,"all-gather B's tokens")+solid(450,46,190,66,A_MD,"A's Q projection",22)+[T(656,88,"1.39 ms",28,INK,True,"start")]
b+=[tag(168,"After"),T(98,168,"overlapped in one Pallas kernel",23,MUTED,False,"start")]
b+=[R(5,185,469,64,N_MD,NAVY,3,2),T(136,225,"all-gather B's tokens",23,NAVY,"m")]
b+=[R(266,193,200,48,A_MD,A_DK,2,2),T(366,225,"A's Q projection",22,A_DK,"m")]+[T(491,226,"1.03 ms",28,INK,True,"start")]
overlap=svg(800,258,b)

CSS = '''
            :root {
                --ink: #111827;
                --muted: #475569;
                --surface-2: #f1f5f9;
                --navy: #27324a;
            }
            @page {
                size: 42in 40in;
                margin: 0;
            }
            * {
                box-sizing: border-box;
            }
            html,
            body {
                margin: 0;
                width: 42in;
                height: 40in;
            }
            body {
                font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
                color: var(--ink);
                font-size: 0.45in;
                line-height: 1.34;
                display: flex;
                flex-direction: column;
                background: #ffffff;
            }
            header {
                padding: 0.5in 0.8in 0.3in;
                text-align: center;
            }
            h1 {
                font-size: 1.18in;
                line-height: 1.05;
                letter-spacing: -0.02em;
                margin: 0 0 0.16in;
            }
            header .who {
                font-size: 0.56in;
                color: var(--muted);
            }
            main {
                flex: 1;
                min-height: 0;
                display: grid;
                grid-template-columns: 12.9in 13.5in 1fr;
                column-gap: 0.85in;
                padding: 0.45in 0.8in 0.6in;
            }
            .col {
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                min-height: 0;
            }
            section {
                display: flex;
                flex-direction: column;
                min-height: 0;
                margin-bottom: 0.42in;
            }
            section:last-child {
                margin-bottom: 0;
            }
            section.grow {
                flex: 1;
            }
            h2 {
                color: var(--navy);
                text-align: left;
                font-size: 0.62in;
                line-height: 1.15;
                font-weight: 700;
                word-spacing: 0.04em;
                margin: 0 0 0.26in;
                padding: 0 0 0.09in;
                border-bottom: 0.06in solid var(--navy);
            }
            p {
                margin: 0 0 0.18in;
            }
            ul {
                margin: 0;
                padding-inline-start: 0.42in;
            }
            li {
                margin-bottom: 0.16in;
            }
            li:last-child {
                margin-bottom: 0;
            }
            code {
                font-family: Menlo, monospace;
                font-size: 0.84em;
                background: var(--surface-2);
                padding: 0.01in 0.03in;
                border-radius: 0.05in;
            }
            .lede {
                color: var(--muted);
                margin: -0.06in 0 0.16in;
            }
            .diag {
                margin: 0.4in 0 0.14in;
            }
            h2 + .diag {
                margin-top: 0.08in;
            }
            .diag svg {
                display: block;
                width: 100%;
                height: auto;
            }
            .fig {
                flex: 1;
                min-height: 0;
                display: flex;
                align-items: center;
                justify-content: center;
            }
            .fig img {
                width: 100%;
                height: 100%;
                object-fit: contain;
                object-position: top;
            }
'''

html=f'''<!doctype html>
<html lang="en">
    <head>
        <meta charset="utf-8" />
        <title>Improving the LLM serving Pareto frontier with AFD on TPUs</title>
        <style>{CSS}</style>
    </head>
    <body>
        <header>
            <h1>Improving the LLM serving Pareto frontier with AFD on TPUs</h1>
            <div class="who">Charlie Xue, Rohan Anne, Akhil Chilaka, Jerry Ji</div>
        </header>

        <main>
            <div class="col">
                <section>
                    <h2>Attention&ndash;FFN disaggregation (AFD)</h2>
                    <div class="diag">{afd}</div>
                    <ul>
                        <li><b>Idea:</b> attention is bound by KV-cache reads and grows with context length, but MoE experts are efficient only at large batch sizes. AFD puts them on separate chips so each can be batched and scaled on its own. On GPUs, ByteDance&rsquo;s MegaScale&#8209;Infer uses AFD to get up to 1.9&times; higher throughput per GPU, and we build and optimize AFD for TPUs.</li>
                        <li><b>Setup:</b> we serve Qwen3-30B-A3B, a 128-expert MoE with top-8 routing, on 8 TPU v6e chips and compare against colocated serving on 4 replicas of 2 chips, where each chip holds 16 experts with 8&#8209;bit weights.</li>
                    </ul>
                </section>

                <section>
                    <h2>Why our first AFD was slow</h2>
                    <p>Our midpoint AFD on vLLM (<code>torch_tpu</code>) trailed colocated serving by 44% at 128 users. It had 3 main problems:</p>
                    <ul>
                        <li><b>Wasted work:</b> <code>torch_tpu</code> has no runtime branching, so expert chips also ran attention on padding.</li>
                        <li><b>Serialization:</b> the two chip groups took turns, so each sat idle for half of every layer.</li>
                        <li><b>Slow exchange:</b> the all-gather passes tokens chip to chip around a ring, and our ring order forced two 4-hop jumps across the 2&times;4 chip mesh.</li>
                    </ul>
                </section>

                <section class="grow">
                    <h2>What each step added</h2>
                    <p class="lede">Output throughput at 128 users, 1K in / 256 out (tokens/s)</p>
                    <div class="fig">
                        <img data-fig="fig_ablation" src="fig_ablation.svg" alt="Throughput after each fix at 128 users, from 3,163 to 5,180 tokens/s against colocated 4,284" />
                    </div>
                </section>
            </div>

            <div class="col">
                <section>
                    <h2>1. Removing wasted work</h2>
                    <div class="diag">{skip}</div>
                    <ul>
                        <li>We rebuilt AFD in pure JAX (<code>sglang-jax</code>) and used <code>lax.cond</code> so each chip branches on its role and expert chips skip attention.</li>
                        <li>In prefill, each expert chip gathers only the routes to its own 32 experts instead of all 8 per token, so reassembling expert outputs is 2.9&times; faster.</li>
                    </ul>
                </section>

                <section>
                    <h2>2. Overlapping the two groups</h2>
                    <div class="diag">{pingpong}</div>
                    <ul>
                        <li>Like MegaScale-Infer on GPUs, we split every decode and prefill batch into micro-batches A and B so the experts process one while attention processes the other. In prefill, A writes its KV cache before B reads it, so B&rsquo;s tokens still attend to every earlier token.</li>
                    </ul>
                </section>

                <section>
                    <h2>3. Speeding up the exchange</h2>
                    <div class="diag">{snake}</div>
                    <ul>
                        <li>Ordering the ring as a snake puts every hop on a direct link and cuts exchange time by 25%.</li>
                    </ul>
                    <div class="diag">{overlap}</div>
                    <ul>
                        <li>Gathering micro-batch B&rsquo;s tokens does not depend on A&rsquo;s Q projection, so our Pallas kernel runs both at once. It also sends tokens both ways around the ring to match XLA&rsquo;s transfer speed, because our first one-way version was 15% slower.</li>
                    </ul>
                </section>
            </div>

            <div class="col">
                <section class="grow">
                    <h2>AFD vs. colocated serving</h2>
                    <div class="fig">
                        <img data-fig="fig_pareto" src="fig_pareto.svg" alt="Throughput against concurrent users for AFD and colocated serving on three workloads" />
                    </div>
                </section>
            </div>
        </main>
    </body>
</html>
'''
OUT.write_text(html)
