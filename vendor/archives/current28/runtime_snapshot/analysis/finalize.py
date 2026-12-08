"""Preservation/completeness audit, readable report, inventory and archive."""
import collections
import math
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from runtime_common import *


def main():
    result = load(OUT / 'checks/summary.json'); assert result['passed']
    frozen = verify_frozen()
    source_version = numerics()['source_common'].verify()['fingerprint']
    assert source_version == load(OUT / 'protocol.json')['source_version']
    old_zip = BASE / 'GBFES_exploratory28_DIF_comparators10_20261101/GBFES_28数据集_DIF版_AUC结果包.zip'
    two_zip = BASE / 'GBFES_exploratory28_DIF_replace2_20261101/GBFES_新增两数据集_结果包.zip'
    with zipfile.ZipFile(old_zip) as z: old = json.loads(z.read('范围与协议.json'))
    with zipfile.ZipFile(two_zip) as z: added = json.loads(z.read('范围与协议.json'))
    replacement = added['replacements']
    final_list = sorted(replacement.get(d,d) for d in old['datasets'])
    assert final_list == [r['dataset'] for r in read_csv(OUT / '最终28数据集清单.csv')]
    save(OUT / 'checks/最终清单来源核验.json', dict(passed=True, datasets=final_list, replacements=replacement,
         archives=[dict(file=str(p),sha256=sha(p)) for p in (old_zip,two_zip)]))
    preserved = []
    for path, expected in load(OUT / 'source_asset_hashes.json').items():
        actual = sha(path); preserved.append(dict(file=path, sha256=actual, unchanged=actual==expected))
    assert all(r['unchanged'] for r in preserved)
    write_csv(OUT / 'checks/来源文件保持不变.csv', preserved)
    input_files = []
    for manifest in sorted((OUT / 'inputs').glob('*/manifest.json')):
        metadata = load(manifest)
        for name, expected in metadata['input_files'].items():
            actual = sha(manifest.parent / name)
            assert actual == expected
            input_files.append(dict(file=str((manifest.parent/name).relative_to(OUT)), sha256=actual, passed=True))
    write_csv(OUT / 'checks/输入副本完整性.csv', input_files)
    nums = load(OUT / 'analysis/summary_numerical.json')
    rows = read_csv(OUT / '逐次运行时间.csv'); plan = read_csv(OUT / 'task_plan.csv')
    assert len(rows) == len(plan) == 168
    assert len({(r['dataset'], r['seed'], r['method']) for r in rows}) == 168
    assert len(nums) == 28 and [r['dataset'] for r in nums] == sorted(r['dataset'] for r in nums)
    bykey = {(r['dataset'],int(r['seed']),r['method']):r for r in rows}
    for ds in [r['dataset'] for r in nums]:
        for seed in (42,43,44):
            order = [r['method'] for r in plan if r['dataset']==ds and int(r['seed'])==seed]
            assert order == (['GBFES','LOF'] if seed==43 else ['LOF','GBFES'])
        for method in ('LOF','GBFES'):
            values = [int(bykey[(ds,s,method)]['elapsed_ns'])/1e9 for s in (42,43,44)]
            mean = sum(values)/3
            sd = math.sqrt(sum((v-mean)**2 for v in values)/2)
            r = next(r for r in nums if r['dataset']==ds)
            assert math.isclose(mean, r[method+'_mean_seconds'], rel_tol=1e-14, abs_tol=1e-14)
            assert math.isclose(sd, r[method+'_sample_std_seconds'], rel_tol=1e-12, abs_tol=1e-14)
    table = (OUT / '第6_5节_左右两栏运行时间表.tex').read_text()
    for r in nums:
        escaped = r['display_name'].replace('_', r'\_')
        assert table.count(escaped+' &') == 1
        for m in ('LOF','GBFES'):
            assert f"{r[m+'_mean_seconds']:.4f} \\pm {r[m+'_sample_std_seconds']:.4f}" in table
    compiler = next((p for p in ('pdflatex','xelatex','tectonic') if shutil.which(p)), None)
    save(OUT / 'checks/LaTeX核验.json', dict(passed=True, expected_dataset_rows=28, left_panel_rows=14,
        right_panel_rows=14, CSV_values_and_names_identical=True, compiler_available=compiler,
        compilation_performed=False, requires='booktabs', validation='checked layout and all values; no installed TeX compiler'))
    process = subprocess.run(['ps','-eo','pid,ppid,pcpu,etime,comm'],capture_output=True,text=True,check=True)
    (OUT / 'checks/processes_after_run.txt').write_text(process.stdout)
    counts = result['faster_dataset_counts']; gm = result['GBFES_equal_dataset_mean_seconds']; lm = result['LOF_equal_dataset_mean_seconds']
    ratio = result['GBFES_over_LOF_macro_mean_ratio']; env = load(OUT / 'environment.json')
    maximum = max(rows, key=lambda r: int(r['elapsed_ns']))
    slowest = max(nums, key=lambda r:r['GBFES_mean_seconds'])
    fastest = min(nums, key=lambda r:r['GBFES_over_LOF_ratio'])
    per_method = {}
    for method in ('GBFES','LOF'):
        valid = [r for r in rows if r['method']==method]
        per_method[method] = dict(n=len(valid), peak_MiB=max(int(r['peak_RSS_bytes']) for r in valid)/2**20,
            maximum_scoring_seconds=max(int(r['elapsed_ns'])/1e9 for r in valid))
    report = f'''第6.5节 Execution Runtime Analysis：固定参数测试批次评分耗时

结论
168/168次正式测量完成并通过归档一致性核验，28个数据集均完成两种方法、三个种子。没有缺失、超时、内存不足或失败；没有复用旧耗时，没有重做参数搜索。
先对每个数据集的42/43/44三个种子求均值，再对28个数据集等权平均：
GBFES：{gm:.4f}秒；LOF：{lm:.4f}秒；两者总体均值之比GBFES/LOF：{ratio:.4f}。
按每个数据集的三次平均耗时比较，GBFES更快{counts.get('GBFES',0)}个，LOF更快{counts.get('LOF',0)}个，持平{counts.get('tie',0)}个。
当前冻结实现的测量结果不支持GBFES比标准LOF更快。GBFES计入了完整粒球处理、全局和局部评分及必需的认证排序，不能据此把差异全部归因于某个单独组件；本轮没有额外进行组件计时或改写算法。

数据、参数与统计口径
最终28个数据集来自原DIF版28个清单，用satimage2、iris_Irisvirginica_11_variant1替换annthyroid、audiology_variant1。最终清单单独保存，所有CSV按数据集英文标识字母顺序排列，并保留表1显示名称和table_order。
复用11月1日主比较归档的实际测试索引、样本顺序和种子42/43/44：一半正常样本作为正常训练集，其余正常样本与全部异常样本组成完整测试批次。本次只对该测试批次评分。
主比较参数是在完整测试集标签上择优得到，本次从每次归档直接恢复GBFES的alpha、beta、实际sigma和LOF的已选k，不重新搜索。sigma使用归档的精确有理数值，没有重新估计尺度，也没有用beta替代实际sigma。
GBFES固定L=8、邻居数上限8、最近1个其他MGB扩展、局部方案A、稳定数值计算和认证排序。LOF使用PyOD2.0.6，n_jobs=1、novelty=False、n_neighbors=min(归档k,测试样本数-1)，得分为decision_scores_，高分表示更异常，不按AUC翻转方向。
均值和样本标准差在原始纳秒计时上计算，标准差分母为3-1，即ddof=1，再格式化到秒和四位小数。每数据集耗时比=该数据集GBFES三次耗时均值/LOF三次耗时均值；总体比={ratio:.4f}是总体均值之比。28个单数据集比值的算术平均为{result['mean_of_dataset_ratios']:.4f}，二者分母定义不同。
三次测量对应三个不同划分；所报标准差包含输入划分差异，不能解释为同一输入重复计时的测量误差。当前28个数据集是事后选定的探索性集合，本结果描述当前冻结实现和该集合。

准确计时边界
计时前完成依赖导入、固定合成输入预热、原始测试特征和参数加载、预处理统计量与实际sigma恢复。
GBFES计时从复制原始测试特征并应用归档MinMax变换开始，包括从零构建原始GB、MGB合并、最近MGB扩展、局部LOF及方案A归一化、固定实际sigma下的高斯关系和GRFE、固定alpha融合、最终认证排序，至返回该次评分结果为止。
LOF计时从复制原始测试特征并应用相同归档MinMax变换开始，包括按固定k构造、拟合测试批次LOF并取得decision_scores_，至返回该次评分结果为止。
预处理采用冻结适配器原有布尔列索引和回填操作，直接恢复完整测试批次拟合的MinMax统计量；统计量拟合不计时。
两者均使用time.perf_counter_ns高精度单调墙钟。导入、预热、输入/参数/统计量加载、带宽尺度拟合、选参、文件读写、AUC计算、归档或独立参考核验和结果导出均在计时外。
每次GBFES都从原始测试特征重新分球，评分前没有读取粒球、几何、局部得分、全局得分或排序缓存；评分结束后才读取归档结构和分数进行核验。

公平性、预热与资源
CPU：{env['CPU']}
操作系统：{env['OS']}；Ubuntu22.04.5LTS，详见environment.json中的os_release。
Python：{env['python'].splitlines()[0]}；解释器{env['executable']}。
依赖：{json.dumps(env['dependencies'],ensure_ascii=False)}。
全部正式评分在同一服务器串行运行，固定CPU核心{env['scoring_cpu_affinity']}，OMP、OpenBLAS、MKL、NumExpr、Numba、BLIS、FLINT等线程设置为1，并逐次核验threadpoolctl的生效值。容器CPU配额{env['cpu_quota']}，内存上限{env['memory_limit_bytes']}字节。
每个正式测量使用独立进程，先在固定default_rng(70923)生成的64×4正态合成数据上分别预热LOF和GBFES。预热参数L=8、k=8、alpha=0.5、实际sigma=0.4，不使用真实任务结构或标签。
执行顺序预先冻结：数据集按字母顺序，种子42/43/44；42、44先LOF后GBFES，43先GBFES后LOF。正式评分时间区间逐一核对无重叠；计时期间没有启动其他实验任务。进程概况保存在checks/processes_before_run.txt和processes_after_run.txt。
每次正式评分设置3600秒上限，排队、导入、预热和独立核验不进入评分时间。最长一次正式评分为{maximum['dataset']}种子{maximum['seed']}的{maximum['method']}：{int(maximum['elapsed_ns'])/1e9:.4f}秒。

峰值内存定义
每次进程在预热、输入加载和回收后，计时前使用Linux/proc/self/clear_refs=5把RSS高水位重置为当前RSS；计时后、独立核验之前读取getrusage(RUSAGE_SELF).ru_maxrss，单位由KiB换算为字节。
逐次结果同时提供baseline_RSS_bytes、peak_RSS_bytes和peak_RSS_increase_bytes。峰值是评分阶段整个进程的常驻内存峰值，包含已加载的共用依赖、原始输入和预热后仍保留的内存，不是模型独占内存或新增分配总量；两个方法使用相同预热及依赖环境。
GBFES评分阶段最高RSS为{per_method['GBFES']['peak_MiB']:.4f}MiB；LOF为{per_method['LOF']['peak_MiB']:.4f}MiB。文件读写及后续核验占用不纳入该阶段峰值。

核验与来源保护
所有84次GBFES均核验新建原始GB分区、几何距离、最近组参考集合及顺序、原始局部LOF、精确归一化分量、最终认证排序及真实并列、AUC与归档一致；全部84次LOF原始分数逐元素等于归档。索引和标签顺序均完全一致。
每个AUC除冻结函数外，还以独立秩和公式复算，再由分析脚本以正负样本有序组计数公式复算；没有用有损float预览构造GBFES排序。
源代码/协议指纹：{source_version}。
本轮计时包装器、冻结副本、协议、环境和输入清单指纹：{frozen}。
原主比较代码注册表核验通过，{len(preserved)}个使用到的归档来源文件保持原哈希。旧训练协议计时、含搜索的主实验耗时及消融任务耗时均因边界或输入不匹配而排除复用，详见复用记录.csv。
原有实验结果、数据集清单和论文文件未修改；本轮没有运行其他基线、消融、ROC、统计检验或参数敏感性实验。

交付文件
逐次运行时间.csv：168次时间、原始纳秒、AUC、参数、内存、状态和来源。
逐数据集_运行时间均值标准差及耗时比.csv：28行的均值、ddof=1标准差、GBFES/LOF比。
逐种子_配对耗时比.csv、总体平均运行时间.csv、最终28数据集清单.csv。
第6_5节_左右两栏运行时间表.tex：左右各14个数据集，单位秒，均值±样本标准差，四位小数；需booktabs。
第6_5节_可复制英文段落.tex：可粘贴到当前论文的运行时间说明。
inputs/：原始测试特征、索引、标签、归档参数/预处理统计量及核验参考；tasks/：逐次测量、分数或认证排序和核验材料。
code/与frozen/：计时控制代码及字节一致的冻结科学实现；analysis/：独立汇总和复算；checks/：完整性及来源核验；logs/：执行日志。
LaTeX已与CSV逐项核对，环境没有TeX编译器，本轮未编译PDF。统计汇总仅使用全部通过核验的28个数据集，分母28，配对种子分母84。
'''
    (OUT / '第6_5节_运行时间实验报告.txt').write_text(report)
    save(OUT / 'checks/完整性报告.json', dict(passed=True, measurements=168, datasets=28, seeds=[42,43,44],
        measurements_per_method=84, paired_seed_denominator=84, dataset_denominator=28,
        missing=0, timeout=0, out_of_memory=0, failed=0, reused=0,
        unchanged_source_files=len(preserved), verified_input_copy_files=len(input_files),
        original_source_version_verified=source_version, timer_code_fingerprint=frozen,
        ddof1_statistics_independently_recomputed=True, fixed_order_verified=True,
        no_scoring_overlap=True, no_other_experiments_run=True, paper_not_modified=True,
        latex_values_verified=True, latex_PDF_compiled=False, timestamp_unix=time.time()))
    analysis_files = [p for p in (OUT / 'analysis').glob('*.py')]
    save(OUT / 'analysis/code_versions.json', dict(files=[dict(file=str(p.relative_to(OUT)),sha256=sha(p)) for p in sorted(analysis_files)],
        scientific_measurement_registry=frozen))
    archive = OUT / 'GBFES_第6_5节_最终28数据集_运行时间结果包.zip'
    files = sorted(p for p in OUT.rglob('*') if p.is_file() and p != archive and p.name not in ('文件校验.csv','交付记录.json')
                   and '__pycache__' not in p.parts and p.suffix != '.pyc')
    inventory = [dict(file=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=sha(p)) for p in files]
    write_csv(OUT / '文件校验.csv', inventory)
    files += [OUT / '文件校验.csv']
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files: z.write(p,str(p.relative_to(OUT)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(files)
    delivery = dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),files=len(files),
        all_168_measurements_verified=True, source_files_unchanged=True, created_unix=time.time())
    save(OUT / '交付记录.json',delivery)
    print(json.dumps(delivery,ensure_ascii=False,indent=2))


if __name__ == '__main__': main()
