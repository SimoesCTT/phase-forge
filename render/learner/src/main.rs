// Copyright © 2026 Americo Simoes (OLYSSIPO / SimoesCTT). All rights reserved.
// Phase Forge Source-Available Licence 1.0 — see LICENSE / COPYRIGHT.md. Not open source.
//! Phase Forge Render learner — Rust core (2026-12-29).
//! Same maths/state/endpoints/diet as render/app.py (Python), but the
//! learning loop, HTTP server and bookkeeping run in Rust: thousands
//! of learn steps per second on free CPU instead of Python's pace.
//! HTTPS fetching shells out to curl (fallback: python3 urllib) —
//! std-only Rust has no TLS; the hot loop never touches it.
//! Licence-clean diet only. No spending. GitHub is its memory.
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const ALPHABET: &[u8] = b" abcdefghijklmnopqrstuvwxyz0123456789.,;:!?'-()/\n\"_=#*+<>[]{}|&%$@\\`~^";
const NSYM: usize = 70;
const N: usize = 128;
const DIM: usize = 640; // z 2N + qpair 2N + qborn N
const ALPHA: f64 = 2.0;
const COUPLING: f64 = 0.16;
const LR: f64 = 0.05;
const GC: f64 = 0.73736887808;
const GS: f64 = 0.67549029426;
const REPO: &str = "SimoesCTT/phase-forge";
const STATE_PATH: &str = "render/state.json";
const BOOKS: &[(u32, &str)] = &[
    (1342,"Pride and Prejudice"),(84,"Frankenstein"),(11,"Alice's Adventures in Wonderland"),
    (1661,"Sherlock Holmes"),(1400,"Great Expectations"),(2701,"Moby Dick"),(2814,"Dubliners"),
    (219,"Heart of Darkness"),(158,"Emma"),(161,"Sense and Sensibility"),(105,"Persuasion"),
    (1260,"Jane Eyre"),(768,"Wuthering Heights"),(345,"Dracula"),(174,"The Picture of Dorian Gray"),
    (35,"The Time Machine"),(36,"The War of the Worlds"),(74,"Tom Sawyer"),(514,"Little Women"),
    (120,"Treasure Island"),(12,"Through the Looking-Glass"),
    (844,"The Importance of Being Earnest (play)"),(3825,"Pygmalion (play)"),(1513,"Romeo and Juliet (play)")];
const FEEDS: &[(&str,&str,&str)] = &[
    ("NASA Science","https://science.nasa.gov/feed/","US gov public domain"),
    ("NASA Technology","https://www.nasa.gov/technology/feed/","US gov public domain"),
    ("NIST News","https://www.nist.gov/news-events/news/rss.xml","US gov public domain"),
    ("NIST Information Technology","https://www.nist.gov/news-events/information%20technology/rss.xml","US gov public domain"),
    ("PLOS ONE","https://journals.plos.org/plosone/feed/atom","CC BY"),
    ("PLOS Computational Biology","https://journals.plos.org/ploscompbiol/feed/atom","CC BY"),
    ("eLife","https://elifesciences.org/rss/recent.xml","CC BY"),
    ("Rust Blog","https://blog.rust-lang.org/feed.xml","MIT/Apache-2.0"),
    ("Stack Overflow rust","https://stackoverflow.com/feeds/tag?tagnames=rust&sort=newest","CC BY-SA"),
    ("Stack Overflow python","https://stackoverflow.com/feeds/tag?tagnames=python&sort=newest","CC BY-SA"),
    ("Stack Overflow machine-learning","https://stackoverflow.com/feeds/tag?tagnames=machine-learning&sort=newest","CC BY-SA")];
const CODE_TEXTS: &[(&str,&str)] = &[
    ("Aegis README (code/docs)","https://raw.githubusercontent.com/SimoesCTT/aegis-ai-blocker/main/README.md"),
    ("Phase Forge README (code/docs)","https://raw.githubusercontent.com/SimoesCTT/phase-forge/main/README.md"),
    ("UniC README (code/docs)","https://raw.githubusercontent.com/SimoesCTT/UniC/main/README.md")];
const PEERS: &[&str] = &["https://phase-forge.onrender.com/health",
                         "https://phase-forge-v4h3.onrender.com/health"];

fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
fn env(k:&str,d:&str)->String{ std::env::var(k).unwrap_or_else(|_|d.into()) }
fn env_u64(k:&str,d:u64)->u64{ env(k,"").parse().unwrap_or(d) }
fn shift() -> usize { // hostname shard, same idea as Python INSTANCE_SHIFT
    let h = env("RENDER_EXTERNAL_HOSTNAME","local");
    let mut x: u64 = 1469598103934665603;
    for b in h.bytes() { x ^= b as u64; x = x.wrapping_mul(1099511628211); }
    (x % 100000) as usize
}
fn sym_id(c: u8) -> usize {
    let c = c.to_ascii_lowercase();
    ALPHABET.iter().position(|&a| a == c).unwrap_or(0)
}
fn codebook_phase(sym: usize, osc: usize) -> f64 {
    let mut h = ((sym as u32).wrapping_mul(0x9E3779B1)
        ^ (osc as u32).wrapping_mul(0x85EBCA6B) ^ 0x27D4EB2F) as u32;
    h ^= h >> 15; h = h.wrapping_mul(0x2C1B3C6D);
    h ^= h >> 12; h = h.wrapping_mul(0x297A2D39);
    h ^= h >> 15;
    h as f64 / 4294967296.0 * std::f64::consts::TAU
}

struct Brain {
    seed: usize,
    cos_t: [f64; N], sin_t: [f64; N], decay: [f64; N],
    code_r: Vec<[f64; N]>, code_i: Vec<[f64; N]>,
    zr: [f64; N], zi: [f64; N],
    w: Vec<f64>, // NSYM x DIM row-major
    steps: u64, correct: u64, offset: usize, commits: u64,
    book: String, source: String,
}
impl Brain {
    fn new(seed: usize) -> Self {
        let sh = seed as f64 * 0.37;
        let (lo, hi) = (0.02f64.ln(), 1.2f64.ln());
        let (mut cos_t, mut sin_t, mut decay) = ([0.0;N],[0.0;N],[0.0;N]);
        for i in 0..N {
            let t = (lo + i as f64/(N-1) as f64*(hi-lo)).exp();
            cos_t[i] = (t + sh*0.01).cos(); sin_t[i] = (t + sh*0.01).sin();
            decay[i] = (1.0 - 0.75*t).clamp(0.5, 0.995);
        }
        let mut code_r = vec![[0.0;N]; NSYM];
        let mut code_i = vec![[0.0;N]; NSYM];
        for s in 0..NSYM { for i in 0..N {
            let p = codebook_phase(s,i) + if seed==0 {0.0} else {sh};
            code_r[s][i] = p.cos(); code_i[s][i] = p.sin();
        }}
        Brain { seed, cos_t, sin_t, decay, code_r, code_i,
            zr:[0.0;N], zi:[0.0;N], w: vec![0.0; NSYM*DIM],
            steps:0, correct:0, offset:0, commits:0,
            book:String::new(), source:String::new() }
    }
    fn step(&mut self, sym: usize) {
        let (pr, pi) = (self.zr, self.zi);
        for i in 0..N {
            let prev = if i==0 {N-1} else {i-1};
            let rr = self.decay[i]*(self.cos_t[i]*pr[i]-self.sin_t[i]*pi[i]);
            let ri = self.decay[i]*(self.sin_t[i]*pr[i]+self.cos_t[i]*pi[i]);
            let cr = COUPLING*(GC*pr[prev]-GS*pi[prev]);
            let ci = COUPLING*(GS*pr[prev]+GC*pi[prev]);
            let mut zr = rr+cr+ALPHA*self.code_r[sym][i];
            let mut zi = ri+ci+ALPHA*self.code_i[sym][i];
            let m = (zr*zr+zi*zi).sqrt();
            if m > 3.0 { zr *= 3.0/m; zi *= 3.0/m; }
            self.zr[i]=zr; self.zi[i]=zi;
        }
    }
    fn features(&self, f: &mut [f64; DIM]) {
        let half = N/2;
        f[..N].copy_from_slice(&self.zr);
        f[N..2*N].copy_from_slice(&self.zi);
        for i in 0..half {
            let (a,b,c,d) = (self.zr[i],self.zi[i],self.zr[i+half],self.zi[i+half]);
            f[2*N+i] = a*c-b*d;            // qpair z_i*z_j re
            f[2*N+half+i] = a*d+b*c;       // qpair z_i*z_j im
            f[3*N+i] = a*c+b*d;            // qpair z_i*conj(z_j) re
            f[3*N+half+i] = b*c-a*d;       // qpair z_i*conj(z_j) im
        }
        for i in 0..N { f[4*N+i] = self.zr[i]*self.zr[i]+self.zi[i]*self.zi[i]; } // qborn
    }
    fn scores(&self, f:&[f64;DIM]) -> [f64;NSYM] {
        let mut sc=[0.0;NSYM];
        for s in 0..NSYM {
            let row=&self.w[s*DIM..(s+1)*DIM];
            sc[s]=row.iter().zip(f.iter()).map(|(a,b)|a*b).sum();
        } sc
    }
    fn learn_char(&mut self, sym: usize, nxt: usize) {
        self.step(sym);
        let mut f=[0.0;DIM]; self.features(&mut f);
        let sc=self.scores(&f);
        let pred=(0..NSYM).max_by(|&a,&b|sc[a].partial_cmp(&sc[b]).unwrap()).unwrap();
        if pred==nxt { self.correct+=1; }
        let norm: f64 = f.iter().map(|x|x*x).sum::<f64>()+1.0;
        for s in 0..NSYM {
            let err=(if s==nxt{1.0}else{0.0})-sc[s];
            if err.abs()>1e-9 {
                let g=LR*err/norm;
                for (w,x) in self.w[s*DIM..(s+1)*DIM].iter_mut().zip(f.iter()) { *w+=g*x; }
            }
        }
        self.steps+=1;
    }
    fn learn_ids(&mut self, ids:&[u8]) {
        for k in 0..ids.len().saturating_sub(1) { self.learn_char(ids[k] as usize,ids[k+1] as usize); }
    }
}

struct Shared {
    brains: Vec<Mutex<Brain>>,
    feed_seen: Mutex<HashSet<String>>,
    feed_items: Mutex<u64>, feed_chars: Mutex<u64>, feed_polls: Mutex<u64>,
    feed_last: Mutex<u64>, feed_errors: Mutex<HashMap<String,String>>,
    feed_active: AtomicUsize,
    t_dolly: Mutex<usize>, t_oasst: Mutex<usize>, t_items: Mutex<u64>,
    t_chars: Mutex<u64>, t_cycles: Mutex<u64>, t_live_calls: Mutex<u64>,
    t_live_items: Mutex<u64>, t_last: Mutex<u64>,
    t_errors: Mutex<HashMap<String,String>>,
    robots: Mutex<HashMap<String, Option<Vec<String>>>>,
    started: u64,
}
impl Shared {
    fn total_steps(&self)->u64{ self.brains.iter().map(|b|b.lock().unwrap().steps).sum() }
}
fn trunc(s:&str,n:usize)->&str{let mut e=s.len().min(n);while e>0&&!s.is_char_boundary(e){e-=1;}&s[..e]}
fn sha16(s:&str)->String{ // FNV-1a hex, dedupe only (not security)
    let mut x:u64=1469598103934665603;
    for b in s.bytes(){x^=b as u64;x=x.wrapping_mul(1099511628211);}
    format!("{:016x}",x)
}
fn jesc(s:&str)->String{
    let mut o=String::with_capacity(s.len()+2);
    for c in s.chars(){match c{'"'=>o.push_str("\\\""),'\\'=>o.push_str("\\\\"),
        '\n'=>o.push_str("\\n"),'\r'=>o.push_str("\\r"),'\t'=>o.push_str("\\t"),
        c if (c as u32)<0x20=>o.push_str(&format!("\\u{:04x}",c as u32)),c=>o.push(c)}}
    o
}
// --- HTTPS via curl, fallback python3 urllib (std Rust has no TLS) ---
static FETCH_LOCK: Mutex<()> = Mutex::new(());
static LEARN_LOCK: Mutex<()> = Mutex::new(()); // one learner at a time: 0.1 CPU, health must breathe
fn run_fetch(url:&str, post:Option<&str>, headers:&[String]) -> Option<String> {
    let _guard = FETCH_LOCK.lock().unwrap(); // serialize HTTPS subprocesses: free-tier memory
    let mut cmd=Command::new("curl");
    cmd.args(["-sL","--max-time","60","-A",
        "phase-forge-render (licence-clean learner; +https://simoesctt.github.io/phase-forge/)"]);
    for h in headers { cmd.args(["-H",h]); }
    if let Some(p)=post { cmd.args(["--data-binary",p]); }
    cmd.arg(url).stdout(Stdio::piped()).stderr(Stdio::null());
    if let Ok(out)=cmd.output() {
        if out.status.success() && !out.stdout.is_empty() {
            return Some(String::from_utf8_lossy(&out.stdout).into_owned());
        }
    }
    // fallback: python3 urllib, url+payload via stdin JSON-ish lines
    let script="import sys,urllib.request,json\n\
        d=json.load(sys.stdin)\n\
        req=urllib.request.Request(d['url'],data=(d['post'].encode() if d.get('post') else None),headers=d.get('headers') or {})\n\
        req.add_header('User-Agent','phase-forge-render (licence-clean learner)')\n\
        sys.stdout.write(urllib.request.urlopen(req,timeout=60).read().decode('utf-8','ignore'))";
    let payload=format!("{{\"url\":\"{}\",\"post\":{},\"headers\":{{{}}}}}",
        jesc(url), post.map(|p|format!("\"{}\"",jesc(p))).unwrap_or("null".into()),
        headers.iter().filter_map(|h|h.split_once(": "))
            .map(|(k,v)|format!("\"{}\":\"{}\"",jesc(k),jesc(v))).collect::<Vec<_>>().join(","));
    let mut child=Command::new("python3").args(["-c",script])
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().ok()?;
    child.stdin.as_mut()?.write_all(payload.as_bytes()).ok()?;
    let out=child.wait_with_output().ok()?;
    if out.stdout.is_empty(){None}else{Some(String::from_utf8_lossy(&out.stdout).into_owned())}
}
fn host_of(url:&str)->String{
    url.split("://").nth(1).unwrap_or("").split('/').next().unwrap_or("").to_string()
}
fn robots_allow(sh:&Shared,url:&str)->bool{
    let host=host_of(url);
    {
        let cache=sh.robots.lock().unwrap();
        if let Some(r)=cache.get(&host){ return check_robots(r,url); }
    }
    let rules=run_fetch(&format!("https://{}/robots.txt",host),None,&[]).map(|txt|{
        let mut dis=Vec::new(); let mut applies=false;
        for line in txt.lines(){
            let l=line.split('#').next().unwrap_or("").trim();
            if let Some((k,v))=l.split_once(':'){
                match k.trim().to_ascii_lowercase().as_str(){
                    "user-agent"=>{let v=v.trim();applies=v=="*"||v.eq_ignore_ascii_case("phase-forge-render");}
                    "disallow" if applies && !v.trim().is_empty()=>dis.push(v.trim().to_string()),
                    _=>{}
                }
            }
        } dis
    });
    let ok=check_robots(&rules,url);
    sh.robots.lock().unwrap().insert(host,rules);
    ok
}
fn check_robots(rules:&Option<Vec<String>>,url:&str)->bool{
    match rules{None=>true,Some(dis)=>{
        let path=url.splitn(4,'/').nth(3).map(|p|format!("/{}",p)).unwrap_or("/".into());
        !dis.iter().any(|d|path.starts_with(d.as_str()))
    }}
}
fn fetch_text(sh:&Shared,url:&str)->Result<String,String>{
    if !robots_allow(sh,url){return Err(format!("robots.txt disallows {}",url));}
    run_fetch(url,None,&[]).ok_or_else(||format!("fetch failed {}",url))
}
fn fetch_book(sh:&Shared,gid:u32)->Result<String,String>{
    let mut t=fetch_text(sh,&format!("https://www.gutenberg.org/files/{}/{}-0.txt",gid,gid))?;
    if let Some(i)=t.find("*** START OF"){ if let Some(j)=t[i..].find("***"){ t=t[i+j+3..].to_string(); } }
    if let Some(i)=t.find("*** END OF"){ t.truncate(i); }
    Ok(t)
}
fn learn_text(sh:&Shared,brain:usize,text:&str,label:&str,priority:bool)->usize{
    let ids:Vec<u8>=text.bytes().map(|c|sym_id(c) as u8).collect();
    if priority{sh.feed_active.fetch_add(1,Ordering::SeqCst);}
    let n=ids.len().saturating_sub(1);
    // chunked so HTTP/other brains interleave; Rust chunks are big
    for seg in ids.chunks(201){
        let _g=LEARN_LOCK.lock().unwrap();
        let mut b=sh.brains[brain].lock().unwrap();
        b.source=label.to_string();
        b.learn_ids(seg);
        drop(b);
        std::thread::sleep(Duration::from_millis(20));
    }
    if priority{sh.feed_active.fetch_sub(1,Ordering::SeqCst);}
    n
}

// --- minimal JSON extraction (state/feed/teacher shapes we know) ---
fn json_nums_after(s:&str,key:&str)->Vec<f64>{
    // numbers inside the array following "key":
    let pat=format!("\"{}\"",key);
    let Some(mut i)=s.find(&pat) else {return vec![]};
    i+=pat.len();
    let Some(rel)=s[i..].find('[') else {return vec![]};
    let start=i+rel; let mut depth=0; let mut end=start;
    for (j,c) in s[start..].char_indices(){
        match c{'['=>depth+=1,']'=>{depth-=1;if depth==0{end=start+j;break;}}_=>{}}
    }
    s[start..=end].split(|c:char|!(c.is_ascii_digit()||c=='-'||c=='.'||c=='e'||c=='E'||c=='+'))
        .filter(|t|t.chars().any(|c|c.is_ascii_digit()))
        .filter_map(|t|t.parse().ok()).collect()
}
fn json_u64(s:&str,key:&str)->Option<u64>{
    let pat=format!("\"{}\"",key); let i=s.find(&pat)?+pat.len();
    let rest=s[i..].trim_start_matches(|c:char|c==':'||c.is_whitespace());
    rest.chars().take_while(|c|c.is_ascii_digit()).collect::<String>().parse().ok()
}
fn json_strs(s:&str)->Vec<String>{ // all string literals, unescaped
    let mut out=Vec::new(); let b:Vec<char>=s.chars().collect(); let mut i=0;
    while i<b.len(){
        if b[i]=='"'{
            let mut cur=String::new(); i+=1;
            while i<b.len() && b[i]!='"'{
                if b[i]=='\\' && i+1<b.len(){
                    i+=1;
                    match b[i]{'n'=>cur.push('\n'),'t'=>cur.push('\t'),'r'=>cur.push('\r'),
                        'u' if i+4<b.len()=>{let h:String=b[i+1..i+5].iter().collect();
                            if let Ok(n)=u32::from_str_radix(&h,16){
                                if let Some(c)=char::from_u32(n){cur.push(c);} }
                            i+=4;}
                        c=>cur.push(c)}
                } else {cur.push(b[i]);}
                i+=1;
            }
            out.push(cur);
        }
        i+=1;
    } out
}
fn field_str(obj:&str,key:&str)->Option<String>{
    let pat=format!("\"{}\"",key); let i=obj.find(&pat)?+pat.len();
    let rest=&obj[i..]; let q=rest.find('"')?;
    json_strs(&rest[q..]).into_iter().next()
}
fn b64(data:&[u8])->String{
    const T:&[u8]=b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut o=String::new();
    for c in data.chunks(3){
        let n=((c[0] as u32)<<16)|((*c.get(1).unwrap_or(&0) as u32)<<8)|(*c.get(2).unwrap_or(&0) as u32);
        o.push(T[(n>>18) as usize&63] as char); o.push(T[(n>>12) as usize&63] as char);
        o.push(if c.len()>1{T[(n>>6) as usize&63] as char}else{'='});
        o.push(if c.len()>2{T[n as usize&63] as char}else{'='});
    } o
}
fn brain_state_json(b:&Brain,with_w:bool)->String{
    let acc=if b.steps>0{b.correct as f64/b.steps as f64}else{0.0};
    let mut s=format!("{{\"steps\":{},\"correct\":{},\"accuracy\":{:.4},\"book\":\"{}\",\"source\":\"{}\",\"offset\":{},\"commits\":{},\"seed\":{},\"updated_unix\":{},\"quantum\":\"qpair+qborn\",\"dim\":{},\"engine\":\"rust\"",
        b.steps,b.correct,acc,jesc(&b.book),jesc(&b.source),b.offset,b.commits,b.seed,now(),DIM);
    if with_w{
        s.push_str(",\"W\":[");
        for r in 0..NSYM{
            if r>0{s.push(',');}
            s.push('[');
            for (i,v) in b.w[r*DIM..(r+1)*DIM].iter().enumerate(){
                if i>0{s.push(',');}
                s.push_str(&format!("{:.4}",v));
            }
            s.push(']');
        }
        s.push(']');
    }
    s.push_str(",\"note\":\"Phase Forge Render learner (Rust core): 128 phasors, AERA Quantum qpair+qborn, NLMS readout, licence-clean diet. GitHub is its memory.\"}");
    s
}
fn load_state(sh:&Shared){
    let url=format!("https://raw.githubusercontent.com/{}/main/{}",REPO,STATE_PATH);
    let Some(txt)=run_fetch(&url,None,&[]) else {
        println!("no prior GitHub state (fresh brain)"); return; };
    // split per-brain objects by "seed": occurrences inside brains array
    let brains_part=txt.split("\"brains\"").nth(1).unwrap_or(&txt);
    let chunks:Vec<&str>=brains_part.split("\"steps\"").collect();
    for (bi,chunk) in chunks.iter().skip(1).take(sh.brains.len()).enumerate(){
        let full=format!("\"steps\"{}",chunk);
        let w=json_nums_after(&full,"W");
        let mut b=sh.brains[bi].lock().unwrap();
        if w.len()>=NSYM*DIM{ b.w=w[..NSYM*DIM].to_vec(); }
        else if !w.is_empty(){ // migrate narrower readout by zero-pad per row
            let row=w.len()/NSYM;
            for r in 0..NSYM{ for c in 0..row.min(DIM){ b.w[r*DIM+c]=w[r*row+c]; } }
        }
        b.steps=json_u64(&full,"steps").unwrap_or(0);
        b.correct=json_u64(&full,"correct").unwrap_or(0);
        b.offset=json_u64(&full,"offset").unwrap_or(0) as usize;
        b.commits=json_u64(&full,"commits").unwrap_or(0);
    }
    if let Some(i)=txt.find("\"feed_seen\""){
        let end=txt[i..].find(']').map(|j|i+j).unwrap_or(txt.len());
        let seen:HashSet<String>=json_strs(&txt[i..end]).into_iter().skip(1).collect();
        *sh.feed_seen.lock().unwrap()=seen;
    }
    *sh.feed_items.lock().unwrap()=json_u64(&txt,"feed_items_learned").unwrap_or(0);
    if let Some(t)=txt.split("\"teacher\"").nth(1){
        if let Some(v)=json_u64(t,"dolly_offset"){*sh.t_dolly.lock().unwrap()=(v as usize)%15011;}
        if let Some(v)=json_u64(t,"oasst_offset"){*sh.t_oasst.lock().unwrap()=(v as usize)%84437;}
        *sh.t_items.lock().unwrap()=json_u64(t,"items_learned").unwrap_or(0);
        *sh.t_chars.lock().unwrap()=json_u64(t,"chars_learned").unwrap_or(0);
    }
    println!("resumed from GitHub state: steps={}",sh.total_steps());
}
fn commit_state(sh:&Shared)->bool{
    let tok=env("GITHUB_TOKEN","");
    if tok.is_empty(){println!("GITHUB_TOKEN unset: state in memory only");return false;}
    let headers=vec![format!("Authorization: Bearer {}",tok),
        "Accept: application/vnd.github+json".into()];
    let api=format!("https://api.github.com/repos/{}/contents/{}",REPO,STATE_PATH);
    let cur=run_fetch(&api,None,&headers).unwrap_or_default();
    let sha=field_str(&cur,"sha").unwrap_or_default();
    let seen:Vec<String>={let s=sh.feed_seen.lock().unwrap();
        let mut v:Vec<String>=s.iter().cloned().collect();v.sort();
        v.into_iter().rev().take(4000).collect()};
    let brains:Vec<String>=sh.brains.iter()
        .map(|b|brain_state_json(&b.lock().unwrap(),true)).collect();
    let st=format!("{{\"reservoirs\":{},\"steps\":{},\"engine\":\"rust\",\"brains\":[{}],\"feed_seen\":[{}],\"feed_items_learned\":{},\"teacher\":{{\"dolly_offset\":{},\"oasst_offset\":{},\"items_learned\":{},\"chars_learned\":{}}}}}",
        sh.brains.len(),sh.total_steps(),brains.join(","),
        seen.iter().map(|x|format!("\"{}\"",x)).collect::<Vec<_>>().join(","),
        *sh.feed_items.lock().unwrap(),*sh.t_dolly.lock().unwrap(),
        *sh.t_oasst.lock().unwrap(),*sh.t_items.lock().unwrap(),*sh.t_chars.lock().unwrap());
    let payload=format!("{{\"message\":\"render: phase AI learned (Rust core), state committed [skip ci]\",\"content\":\"{}\",\"branch\":\"main\"{}}}",
        b64(st.as_bytes()), if sha.is_empty(){String::new()}else{format!(",\"sha\":\"{}\"",sha)});
    // PUT via curl (run_fetch POSTs; GitHub contents update needs PUT)
    let mut child=Command::new("curl").args(["-s","--max-time","90","-X","PUT",
        "-H",&format!("Authorization: Bearer {}",tok),
        "-H","Accept: application/vnd.github+json",
        "--data-binary","@-", &api])
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null())
        .spawn().ok();
    let ok=match child{
        Some(mut c)=>{let _=c.stdin.as_mut().unwrap().write_all(payload.as_bytes());
            drop(c.stdin.take());
            c.wait_with_output().map(|o|String::from_utf8_lossy(&o.stdout).contains("\"commit\"")).unwrap_or(false)}
        None=>false};
    if ok{
        let mut b=sh.brains[0].lock().unwrap(); b.commits+=1;
        println!("state committed to GitHub (steps={})",sh.total_steps());
    }
    ok
}

fn clean_html(s:&str)->String{
    let mut o=String::new(); let mut tag=false;
    for c in s.chars(){match c{'<'=>tag=true,'>'=>{tag=false;o.push(' ');}
        c if !tag=>o.push(c),_=>{}}}
    o.replace("&amp;","&").replace("&lt;","<").replace("&gt;",">")
     .replace("&quot;","\"").replace("&#39;","'").replace("&nbsp;"," ")
     .split_whitespace().collect::<Vec<_>>().join(" ")
}
fn tag_text(block:&str,tags:&[&str])->String{
    for t in tags{
        for open in [format!("<{}>",t),format!("<{} ",t)]{
            if let Some(i)=block.find(&open){
                if let Some(gt)=block[i..].find('>'){
                    let rest=&block[i+gt+1..];
                    if let Some(end)=rest.find(&format!("</{}>",t)){
                        let inner=rest[..end].trim()
                            .trim_start_matches("<![CDATA[").trim_end_matches("]]>");
                        if !inner.is_empty(){return clean_html(inner);}
                    }
                }
            }
        }
    } String::new()
}
fn parse_feed(xml:&str)->Vec<(String,String,String)>{
    let mut items=Vec::new();
    for part in xml.split("<item").skip(1).chain(xml.split("<entry").skip(1)){
        let block=trunc(part,20000);
        let title=tag_text(block,&["title"]);
        let summary=tag_text(block,&["description","summary"]);
        let guid=tag_text(block,&["guid","id","link"]);
        if !title.is_empty()||!summary.is_empty(){
            items.push((if guid.is_empty(){title.clone()}else{guid},title,summary));
        }
        if items.len()>=20{break;}
    } items
}
fn extra_items(sh:&Shared)->Vec<(String,String,String,String)>{
    let mut out=Vec::new();
    // Wikipedia featured (CC BY-SA) — yesterday UTC approx via unix days
    let days=(now()/86400) as i64-1;
    let (y,m,d)=civil(days);
    if let Ok(txt)=fetch_text(sh,&format!(
        "https://api.wikimedia.org/feed/v1/wikipedia/en/featured/{:04}/{:02}/{:02}",y,m,d)){
        for chunk in txt.split("\"extract\"").skip(1).take(6){
            if let Some(ex)=json_strs(&format!("\"extract\"{}",chunk)).get(1){
                out.push(("Wikipedia featured".into(),sha16(ex),
                    "Wikipedia featured".into(),ex.clone()));
            }
        }
    } else { sh.feed_errors.lock().unwrap()
        .insert("Wikipedia featured".into(),"fetch failed".into()); }
    // Europe PMC CC-BY AI papers
    let q="%28%22machine%20learning%22%20OR%20%22artificial%20intelligence%22%29%20AND%20OPEN_ACCESS%3AY%20AND%20LICENSE%3A%22cc%20by%22";
    if let Ok(txt)=fetch_text(sh,&format!(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={}&format=json&pageSize=10&sort_date:y&resultType=core",q)){
        for chunk in txt.split("\"title\"").skip(1).take(10){
            let full=format!("\"title\"{}",chunk);
            if let Some(t)=json_strs(&full).get(1){
                let abs=field_str(&full,"abstractText").unwrap_or_default();
                out.push(("Europe PMC AI papers (CC-BY)".into(),sha16(t),t.clone(),clean_html(&abs)));
            }
        }
    }
    // OpenAlex CC-BY (may 429; graceful)
    if let Ok(txt)=fetch_text(sh,
        "https://api.openalex.org/works?filter=primary_location.license:cc-by,concepts.id:C154945302&sort=publication_date:desc&per-page=10&select=id,title,publication_date&mailto=amexsimoes@gmail.com"){
        for chunk in txt.split("\"title\"").skip(1).take(10){
            if let Some(t)=json_strs(&format!("\"title\"{}",chunk)).get(1){
                if !t.is_empty(){out.push(("OpenAlex AI papers (CC-BY)".into(),sha16(t),t.clone(),String::new()));}
            }
        }
    }
    out
}
fn civil(days:i64)->(i64,u32,u32){ // days since epoch -> y/m/d (Hinnant)
    let z=days+719468; let era=z.div_euclid(146097);
    let doe=z.rem_euclid(146097); let yoe=(doe-doe/1460+doe/36524-doe/146096)/365;
    let y=yoe+era*400; let doy=doe-(365*yoe+yoe/4-yoe/100);
    let mp=(5*doy+2)/153; let d=(doy-(153*mp+2)/5+1) as u32;
    let m=if mp<10{mp+3}else{mp-9} as u32;
    (if m<=2{y+1}else{y},m,d)
}
fn feed_learner(sh:Arc<Shared>){
    let poll=env_u64("FEED_POLL_SEC",1800);
    std::thread::sleep(Duration::from_secs(20));
    let mut turn=shift();
    loop{
        let mut budget=env_u64("FEED_CHAR_BUDGET",60000) as i64; // Rust: 10x Python diet/poll
        for (name,url,_lic) in FEEDS{
            match fetch_text(&sh,url){
                Ok(xml)=>{
                    sh.feed_errors.lock().unwrap().remove(*name);
                    for (guid,title,summary) in parse_feed(&xml).into_iter().take(5){
                        if budget<=0{break;}
                        let h=sha16(&format!("{}|{}",name,guid));
                        {let mut seen=sh.feed_seen.lock().unwrap();
                         if seen.contains(&h){continue;} seen.insert(h);}
                        let text=format!("\n{}: {}. {}\n",name,title,summary);
                        let text=trunc(&text,1500);
                        budget-=text.len() as i64;
                        let bi=turn%sh.brains.len(); turn+=1;
                        let n=learn_text(&sh,bi,text,&format!("feed:{}",name),true);
                        *sh.feed_items.lock().unwrap()+=1;
                        *sh.feed_chars.lock().unwrap()+=n as u64;
                        println!("[feed] {} -> brain{} items={} total={}",name,bi,
                            *sh.feed_items.lock().unwrap(),sh.total_steps());
                    }
                }
                Err(e)=>{sh.feed_errors.lock().unwrap().insert(name.to_string(),e);}
            }
            std::thread::sleep(Duration::from_secs(2));
        }
        for (name,guid,title,summary) in extra_items(&sh){
            if budget<=0{break;}
            let h=sha16(&format!("{}|{}",name,guid));
            {let mut seen=sh.feed_seen.lock().unwrap();
             if seen.contains(&h){continue;} seen.insert(h);}
            let text=format!("\n{}: {}. {}\n",name,title,summary);
            let text=trunc(&text,1500);
            budget-=text.len() as i64;
            let bi=turn%sh.brains.len(); turn+=1;
            let n=learn_text(&sh,bi,text,&format!("feed:{}",name),true);
            *sh.feed_items.lock().unwrap()+=1;
            *sh.feed_chars.lock().unwrap()+=n as u64;
        }
        for (label,url) in CODE_TEXTS{
            if let Ok(text)=fetch_text(&sh,url){
                let h=sha16(&text);
                {let mut seen=sh.feed_seen.lock().unwrap();
                 if seen.contains(&h){continue;} seen.insert(h);}
                let bi=turn%sh.brains.len(); turn+=1;
                learn_text(&sh,bi,trunc(&text,20000),
                    &format!("code:{}",label),true);
                println!("[code] {} -> brain{} total={}",label,bi,sh.total_steps());
            }
        }
        *sh.feed_polls.lock().unwrap()+=1;
        *sh.feed_last.lock().unwrap()=now();
        {let mut seen=sh.feed_seen.lock().unwrap();
         if seen.len()>8000{let keep:Vec<String>=seen.iter().cloned().collect();
            *seen=keep.into_iter().rev().take(4000).collect();}}
        std::thread::sleep(Duration::from_secs(poll));
    }
}
fn hf_rows(sh:&Shared,dataset:&str,offset:usize,length:usize)->Result<(String,u64),String>{
    let url=format!("https://datasets-server.huggingface.co/rows?dataset={}&config=default&split=train&offset={}&length={}",
        dataset.replace('/' ,"%2F"),offset,length);
    let txt=fetch_text(sh,&url)?;
    Ok((txt.clone(),json_u64(&txt,"num_rows_total").unwrap_or(0)))
}
const TOPICS:&[&str]=&["greeting a friend","how rain forms","fixing a bicycle tyre",
    "asking directions","what a computer program is","cooking rice well","fractions",
    "Singapore weather","why the moon changes shape","a polite email","football and cricket",
    "planting tomatoes","learning Rust","a good book","electricity for a child",
    "a beach trip","a leaking tap","learning an instrument","gravity","saving money",
    "how ships crossed oceans","vaccines","choosing a phone","stars and planets"];
fn openrouter_teacher(sh:&Shared)->Option<String>{
    let key=env("OPENROUTER_API_KEY","");
    if key.is_empty(){return None;}
    let model=env("TEACHER_MODEL","openrouter/free");
    if model!="openrouter/free" && !model.ends_with(":free"){
        sh.t_errors.lock().unwrap().insert("openrouter".into(),
            format!("refused non-free model {}",model));
        return None;
    }
    let topic=TOPICS[((now()/3600) as usize+shift())%TOPICS.len()];
    let payload=format!("{{\"model\":\"{}\",\"max_tokens\":400,\"temperature\":0.8,\"messages\":[{{\"role\":\"system\",\"content\":\"Write a short natural teaching dialogue, alternating lines starting 'user:' and 'assistant:'. No preamble.\"}},{{\"role\":\"user\",\"content\":\"A dialogue about {}. Six to ten exchanges.\"}}]}}",
        jesc(&model),topic);
    *sh.t_live_calls.lock().unwrap()+=1;
    let txt=run_fetch("https://openrouter.ai/api/v1/chat/completions",Some(&payload),
        &[format!("Authorization: Bearer {}",key),"Content-Type: application/json".into()])?;
    field_str(&txt,"content").map(|t|trunc(&t,3000).to_string())
}
fn teacher_learner(sh:Arc<Shared>){
    let every=env_u64("TEACHER_EVERY_SEC",600);
    std::thread::sleep(Duration::from_secs(45));
    let mut turn=shift(); let mut last_live=0u64;
    loop{
        let mut budget=env_u64("TEACHER_CHAR_BUDGET",45000) as i64; // Rust: 10x
        let rows=env_u64("TEACHER_ROWS",20) as usize; // Rust: 10x rows/cycle
        let mut texts:Vec<(String,String)>=Vec::new();
        let off=*sh.t_dolly.lock().unwrap();
        match hf_rows(&sh,"databricks/databricks-dolly-15k",off,rows){
            Ok((txt,total))=>{
                *sh.t_dolly.lock().unwrap()=(off+rows)%(if total>0{total as usize}else{15011});
                sh.t_errors.lock().unwrap().remove("dolly");
                for chunk in txt.split("\"instruction\"").skip(1){
                    let full=format!("\"instruction\"{}",chunk);
                    if let (Some(q),Some(a))=(json_strs(&full).get(1).cloned(),
                        field_str(&full,"response")){
                        if !q.trim().is_empty()&&!a.trim().is_empty(){
                            texts.push(("teacher:dolly".into(),
                                format!("\nuser: {}\nassistant: {}\n",q.trim(),a.trim())));
                        }
                    }
                }
            }
            Err(e)=>{sh.t_errors.lock().unwrap().insert("dolly".into(),e);}
        }
        let off=*sh.t_oasst.lock().unwrap();
        match hf_rows(&sh,"OpenAssistant/oasst1",off,rows*8){
            Ok((txt,total))=>{
                *sh.t_oasst.lock().unwrap()=(off+rows*8)%(if total>0{total as usize}else{84437});
                sh.t_errors.lock().unwrap().remove("oasst");
                let mut kept=0;
                for chunk in txt.split("\"text\"").skip(1){
                    if kept>=rows{break;}
                    let full=format!("\"text\"{}",chunk);
                    let lang=field_str(&full,"lang").unwrap_or_default();
                    if lang!="en"{continue;}
                    if let Some(body)=json_strs(&full).get(1){
                        if body.trim().is_empty(){continue;}
                        let role=field_str(&full,"role").unwrap_or_default();
                        let who=if role=="prompter"{"user"}else{"assistant"};
                        texts.push(("teacher:oasst".into(),
                            format!("\n{}: {}\n",who,body.trim())));
                        kept+=1;
                    }
                }
            }
            Err(e)=>{sh.t_errors.lock().unwrap().insert("oasst".into(),e);}
        }
        if now()-last_live>=3600{
            last_live=now();
            if let Some(live)=openrouter_teacher(&sh){
                texts.insert(0,("teacher:openrouter-free".into(),format!("\n{}\n",live)));
                *sh.t_live_items.lock().unwrap()+=1;
            }
        }
        for (label,text) in texts{
            if budget<=0{break;}
            let text=trunc(&text,1100);
            budget-=text.len() as i64;
            let bi=turn%sh.brains.len(); turn+=1;
            let n=learn_text(&sh,bi,text,&label,true);
            *sh.t_items.lock().unwrap()+=1;
            *sh.t_chars.lock().unwrap()+=n as u64;
        }
        *sh.t_cycles.lock().unwrap()+=1;
        *sh.t_last.lock().unwrap()=now();
        println!("[teacher] items={} total={}",*sh.t_items.lock().unwrap(),sh.total_steps());
        std::thread::sleep(Duration::from_secs(every));
    }
}

fn book_learner(sh:Arc<Shared>,bi:usize){
    let chunk=env_u64("LEARN_CHUNK",200) as usize; // Rust: 80x Python chunk
    let mut idx=bi+shift();
    loop{
        let (gid,title)=BOOKS[idx%BOOKS.len()]; idx+=sh.brains.len();
        let text=match fetch_book(&sh,gid){
            Ok(t)=>t, Err(e)=>{println!("fetch failed {} {}",title,e);
                std::thread::sleep(Duration::from_secs(60));continue;}
        };
        let ids:Vec<u8>=text.bytes().map(|c|sym_id(c) as u8).collect();
        let mut pos={let mut b=sh.brains[bi].lock().unwrap();
            b.book=title.to_string(); b.source=format!("book:{}",title);
            if b.offset>0 && ids.len()>chunk+2{b.offset%(ids.len()-chunk-1)}else{0}};
        while pos+chunk<ids.len(){
            {
                let _g=LEARN_LOCK.lock().unwrap();
                let mut b=sh.brains[bi].lock().unwrap();
                b.learn_ids(&ids[pos..=pos+chunk]);
                b.offset=pos+chunk;
                drop(b);
                std::thread::sleep(Duration::from_millis(20));
            }
            pos+=chunk;
            // tiny yield only: Rust loop is the point. Feed priority pause.
            std::thread::sleep(Duration::from_millis(5)); // duty cycle: leave CPU for HTTP/health on 0.1 CPU
            while sh.feed_active.load(Ordering::SeqCst)>0{
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        sh.brains[bi].lock().unwrap().offset=0;
    }
}
fn committer(sh:Arc<Shared>){
    let every=env_u64("COMMIT_EVERY_SEC",900);
    let mut last=now(); // first commit after full cycle (redeploy loop guard)
    loop{
        if now()-last>=every{ if commit_state(&sh){last=now();} else {last=now();} }
        std::thread::sleep(Duration::from_secs(60));
    }
}
fn peer_pinger(){
    loop{
        for url in PEERS{ let _=run_fetch(url,None,&[]); }
        std::thread::sleep(Duration::from_secs(600));
    }
}
fn feed_names()->Vec<String>{
    let mut v:Vec<String>=FEEDS.iter().map(|f|f.0.to_string()).collect();
    v.extend(["Wikipedia featured","OpenAlex AI papers (CC-BY)",
              "Europe PMC AI papers (CC-BY)"].iter().map(|s|s.to_string()));
    v
}
fn health_json(sh:&Shared)->String{
    let (mut books,mut sources,mut steps)=(Vec::new(),Vec::new(),0u64);
    for b in &sh.brains{let b=b.lock().unwrap();steps+=b.steps;
        books.push(format!("\"{}\"",jesc(&b.book)));
        sources.push(format!("\"{}\"",jesc(&b.source)));}
    format!("{{\"ok\":true,\"engine\":\"rust\",\"steps\":{},\"reservoirs\":{},\"quantum\":\"qpair+qborn\",\"dim\":{},\"books\":[{}],\"book_count\":{},\"sources\":[{}],\"feed_items_learned\":{},\"feed_polls\":{},\"feeds\":[{}],\"teacher_items_learned\":{},\"teacher_chars_learned\":{},\"teacher_live_configured\":{},\"teacher\":[\"Dolly-15k dialogue (CC BY-SA-3.0, Hugging Face)\",\"OpenAssistant oasst1 dialogue (Apache-2.0, Hugging Face)\",\"OpenRouter :free live teacher (only if OPENROUTER_API_KEY set)\"],\"uptime_sec\":{}}}",
        steps,sh.brains.len(),DIM,books.join(","),BOOKS.len(),sources.join(","),
        *sh.feed_items.lock().unwrap(),*sh.feed_polls.lock().unwrap(),
        feed_names().iter().map(|f|format!("\"{}\"",f)).collect::<Vec<_>>().join(","),
        *sh.t_items.lock().unwrap(),*sh.t_chars.lock().unwrap(),
        !env("OPENROUTER_API_KEY","").is_empty(),now()-sh.started)
}
fn state_json(sh:&Shared)->String{
    let brains:Vec<String>=sh.brains.iter()
        .map(|b|brain_state_json(&b.lock().unwrap(),false)).collect();
    let ferr:Vec<String>=sh.feed_errors.lock().unwrap().iter()
        .map(|(k,v)|format!("\"{}\":\"{}\"",jesc(k),jesc(v))).collect();
    let terr:Vec<String>=sh.t_errors.lock().unwrap().iter()
        .map(|(k,v)|format!("\"{}\":\"{}\"",jesc(k),jesc(v))).collect();
    format!("{{\"reservoirs\":{},\"steps\":{},\"engine\":\"rust\",\"book_count\":{},\"feed\":{{\"feeds\":[{}],\"items_learned\":{},\"chars_learned\":{},\"polls\":{},\"last_poll_unix\":{},\"errors\":{{{}}}}},\"teacher\":{{\"items_learned\":{},\"chars_learned\":{},\"cycles\":{},\"live_calls\":{},\"live_items\":{},\"live_configured\":{},\"dolly_offset\":{},\"oasst_offset\":{},\"last_unix\":{},\"errors\":{{{}}}}},\"brains\":[{}]}}",
        sh.brains.len(),sh.total_steps(),BOOKS.len(),
        feed_names().iter().map(|f|format!("\"{}\"",f)).collect::<Vec<_>>().join(","),
        *sh.feed_items.lock().unwrap(),*sh.feed_chars.lock().unwrap(),
        *sh.feed_polls.lock().unwrap(),*sh.feed_last.lock().unwrap(),ferr.join(","),
        *sh.t_items.lock().unwrap(),*sh.t_chars.lock().unwrap(),
        *sh.t_cycles.lock().unwrap(),*sh.t_live_calls.lock().unwrap(),
        *sh.t_live_items.lock().unwrap(),!env("OPENROUTER_API_KEY","").is_empty(),
        *sh.t_dolly.lock().unwrap(),*sh.t_oasst.lock().unwrap(),
        *sh.t_last.lock().unwrap(),terr.join(","),brains.join(","))
}
fn url_decode(s:&str)->String{
    let b=s.as_bytes(); let mut o=Vec::new(); let mut i=0;
    while i<b.len(){
        match b[i]{b'+'=>o.push(b' '),
            b'%' if i+2<b.len()=>{let h=&s[i+1..i+3];
                o.push(u8::from_str_radix(h,16).unwrap_or(b' '));i+=2;}
            c=>o.push(c)}
        i+=1;
    } String::from_utf8_lossy(&o).into_owned()
}
fn predict_json(sh:&Shared,text:&str,generate:bool)->String{
    // snapshot reservoir state, run, restore (same as Python)
    let mut guards:Vec<_>=sh.brains.iter().map(|b|b.lock().unwrap()).collect();
    let saved:Vec<_>=guards.iter().map(|b|(b.zr,b.zi)).collect();
    for b in guards.iter_mut(){ for c in text.bytes(){ b.step(sym_id(c)); } }
    let ensemble=|guards:&Vec<std::sync::MutexGuard<Brain>>|->[f64;NSYM]{
        let mut tot=[0.0;NSYM];
        for b in guards{let mut f=[0.0;DIM];b.features(&mut f);
            let sc=b.scores(&f);
            for i in 0..NSYM{tot[i]+=sc[i]/guards.len() as f64;}}
        tot};
    let sc=ensemble(&guards);
    let mut order:Vec<usize>=(0..NSYM).collect();
    order.sort_by(|&a,&b|sc[b].partial_cmp(&sc[a]).unwrap());
    let top:Vec<String>=order[..5].iter().map(|&s|
        format!("{{\"char\":\"{}\",\"score\":{:.4}}}",jesc(&(ALPHABET[s] as char).to_string()),sc[s]))
        .collect();
    let mut gen=String::new();
    if generate{
        for _ in 0..160{
            let s=ensemble(&guards);
            let nxt=(0..NSYM).max_by(|&a,&b|s[a].partial_cmp(&s[b]).unwrap()).unwrap();
            gen.push(ALPHABET[nxt] as char);
            for b in guards.iter_mut(){ b.step(nxt); }
        }
    }
    for (b,(zr,zi)) in guards.iter_mut().zip(saved){ b.zr=zr; b.zi=zi; }
    let steps:u64=guards.iter().map(|b|b.steps).sum();
    format!("{{\"text\":\"{}\",\"next_top5\":[{}],\"generated\":\"{}\",\"steps_learned\":{},\"reservoirs\":{},\"engine\":\"rust\"}}",
        jesc(text),top.join(","),jesc(&gen),steps,guards.len())
}
fn handle(sh:&Shared,req:&str)->(u16,&'static str,String){
    let path=req.split_whitespace().nth(1).unwrap_or("/");
    let (route,query)=path.split_once('?').unwrap_or((path,""));
    let text=query.split('&').find_map(|kv|kv.strip_prefix("text="))
        .map(url_decode).unwrap_or_else(||"the quick brown fox".into());
    let text=trunc(&text,500);
    match route{
        "/health"=>(200,"application/json",health_json(sh)),
        "/state"=>(200,"application/json",state_json(sh)),
        "/predict"=>(200,"application/json",predict_json(sh,text,false)),
        "/generate"=>(200,"application/json",predict_json(sh,text,true)),
        "/"=>{
            let books:Vec<String>=sh.brains.iter()
                .map(|b|{let bk=b.lock().unwrap().book.clone();
                    if bk.is_empty(){"waking".into()}else{bk}}).collect();
            (200,"text/html",format!("<!doctype html><title>Phase Forge — alive on Render (Rust)</title><h1>Phase Forge</h1><p>Phase AI learning licence-clean literature on free CPU, Rust core. GitHub is its memory.</p><p>{} parallel reservoirs · steps learned: {} · reading: {} · <a href='/state'>state</a> · <a href='/predict?text=greetings%20my%20friend'>predict</a> · <a href='/generate?text=the%20quick%20brown%20fox'>generate</a> · <a href='https://simoesctt.github.io/phase-forge/'>webpage</a></p>",
                sh.brains.len(),sh.total_steps(),books.join(", ")))
        }
        _=>(404,"application/json","{\"error\":\"not found\"}".into()),
    }
}
fn bench(n:usize){
    let mut b=Brain::new(0);
    let text=b"the quick brown fox jumps over the lazy dog. hello my friend, how are you today? ";
    let ids:Vec<u8>=(0..n).map(|i|sym_id(text[i%text.len()]) as u8).collect();
    let t=std::time::Instant::now();
    b.learn_ids(&ids);
    let el=t.elapsed().as_secs_f64();
    println!("rust bench: {} steps in {:.3}s = {:.0} steps/sec (acc {:.4})",
        b.steps,el,b.steps as f64/el,b.correct as f64/b.steps.max(1) as f64);
}
fn main(){
    let args:Vec<String>=std::env::args().collect();
    if args.get(1).map(|s|s.as_str())==Some("--bench"){
        bench(args.get(2).and_then(|s|s.parse().ok()).unwrap_or(200000));
        return;
    }
    let k=env_u64("RESERVOIRS",4) as usize;
    let sh=Arc::new(Shared{
        brains:(0..k).map(|i|Mutex::new(Brain::new(i))).collect(),
        feed_seen:Mutex::new(HashSet::new()),feed_items:Mutex::new(0),
        feed_chars:Mutex::new(0),feed_polls:Mutex::new(0),feed_last:Mutex::new(0),
        feed_errors:Mutex::new(HashMap::new()),feed_active:AtomicUsize::new(0),
        t_dolly:Mutex::new(shift()%15011),t_oasst:Mutex::new(shift()%84437),
        t_items:Mutex::new(0),t_chars:Mutex::new(0),t_cycles:Mutex::new(0),
        t_live_calls:Mutex::new(0),t_live_items:Mutex::new(0),t_last:Mutex::new(0),
        t_errors:Mutex::new(HashMap::new()),robots:Mutex::new(HashMap::new()),
        started:now()});
    load_state(&sh);
    for bi in 0..k{let s=sh.clone();
        std::thread::spawn(move||book_learner(s,bi));}
    {let s=sh.clone();std::thread::spawn(move||feed_learner(s));}
    {let s=sh.clone();std::thread::spawn(move||teacher_learner(s));}
    {let s=sh.clone();std::thread::spawn(move||committer(s));}
    std::thread::spawn(peer_pinger);
    let port=env_u64("PORT",10000);
    let listener=TcpListener::bind(("0.0.0.0",port as u16)).expect("bind");
    println!("phase-forge-render (Rust core) on :{}",port);
    for stream in listener.incoming(){
        let Ok(mut stream)=stream else{continue};
        let sh=sh.clone();
        std::thread::spawn(move||{
            let _=stream.set_read_timeout(Some(Duration::from_secs(10)));
            let mut buf=[0u8;8192];
            let n=stream.read(&mut buf).unwrap_or(0);
            let req=String::from_utf8_lossy(&buf[..n]).into_owned();
            let (code,ctype,body)=handle(&sh,&req);
            let resp=format!("HTTP/1.1 {} OK\r\nContent-Type: {}\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                code,ctype,body.len(),body);
            let _=stream.write_all(resp.as_bytes());
        });
    }
}
