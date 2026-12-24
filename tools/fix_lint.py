
p='/workspace/petfinder-pawpledge/web/src/app/page.tsx'; s=open(p).read()
a = """  useEffect(() => {
    if (!model || !samples.length) return;
    const t0 = performance.now();
    samples.forEach((s) => { predict(model, s); riskDrivers(model, s); });
    setQueueMs(performance.now() - t0);
  }, [model, samples]);"""
b = """  useEffect(() => {
    if (!model || !samples.length) return;
    const id = setTimeout(() => {
      const t0 = performance.now();
      samples.forEach((s) => { predict(model, s); riskDrivers(model, s); });
      setQueueMs(performance.now() - t0);
    }, 0);
    return () => clearTimeout(id);
  }, [model, samples]);"""
print('a', a in s); s=s.replace(a,b)
a = """    // Median of repeated runs gives a stable, real measurement of this browser's inference time.
    const times: number[] = [];
    for (let i = 0; i < 9; i++) {
      const t0 = performance.now();
      predict(model, fresh); whatIf(model, fresh); riskDrivers(model, fresh);
      times.push(performance.now() - t0);
    }
    times.sort((a, b) => a - b);
    return { risk: p.risk_calibrated, wi, dr, ms: times[4] };"""
print('b', a in s); s=s.replace(a,"""    return { risk: p.risk_calibrated, wi, dr };""")
a = """  const [showAll, setShowAll] = useState(false);"""
print('c', a in s)
s=s.replace(a, a + """
  const [freshMs, setFreshMs] = useState<number | null>(null);""")
a = """  const setF = (k: string, v: string | number | null)"""
print('d', a in s)
s=s.replace(a, """  useEffect(() => {
    if (!model) return;
    // Real measured browser latency: median of 9 full recomputes (prediction + what-if + drivers).
    const id = setTimeout(() => {
      const times: number[] = [];
      for (let i = 0; i < 9; i++) {
        const t0 = performance.now();
        predict(model, fresh); whatIf(model, fresh); riskDrivers(model, fresh);
        times.push(performance.now() - t0);
      }
      times.sort((a, b) => a - b);
      setFreshMs(times[4]);
    }, 0);
    return () => clearTimeout(id);
  }, [model, fresh]);

""" + a)
a = '{freshResult.ms.toFixed(2)} ms'
print('e', a in s)
s=s.replace(a, '{freshMs == null ? "…" : freshMs.toFixed(2) + " ms"}')
open(p,'w').write(s)
