from matbench.bench import MatbenchBenchmark
for t in ["matbench_phonons","matbench_dielectric"]:
    mb = MatbenchBenchmark(subset=[t], autoload=False); task=getattr(mb,t); task.load()
    df = task.df; print(t, df.shape, df.columns.tolist()); print(df.iloc[:,-1].describe())
    df.to_pickle(f"data/crys/{t}.pkl")
