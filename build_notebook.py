"""Generate a self-contained notebook snapshot without requiring a Jupyter server."""
import argparse
import base64
import io
from contextlib import redirect_stdout
from pathlib import Path
import nbformat as nb
import pandas as pd
from IPython.display import Image
from report_results import build


def workflow(section):
    import inspect
    from src.sota_models import train_model

    section("3.1. Đọc dữ liệu HAI 21.03", """Mặc định, notebook dùng trọng số của seed 42 và dự đoán trên 6.000 giây đầu của test1.csv. Đặt `FULL_EVAL = True` để tính lại ngưỡng trên validation và đánh giá đủ 5 tệp test. Đặt `TRAIN = True` để huấn luyện lại hai mô hình trên HAI 21.03 và tự động đánh giá đầy đủ. Mỗi lần huấn luyện tạo một thư mục riêng. Các bảng từ mục 4 luôn lấy từ lần chạy chính thức.

Chạy từ thư mục gốc hoặc notebooks. Nếu dữ liệu ở nơi khác, đặt biến môi trường DT049_DATA tới thư mục chứa hai-master.zip.""", """import os, sys, time, io, tempfile
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
from src.dataset import (load_hai_split, split_train_val_chronological,
                         TimeSeriesPreprocessor, SlidingWindowDataset)
from src.factories import build_model_factories
from src.protocol import residuals, calibrate, evaluate
from src.scoring import StudentizedTopKScorer, EVTPOTThreshold, smooth_causal
from src.metrics import find_segments
from run_protocol import IDS

TRAIN = False
FULL_EVAL = False
seed = 42
torch.set_num_threads(4)
spec = cfg['datasets']['hai2103']
archive = Path(os.getenv('DT049_DATA', root.parent.parent / 'Dataset')) / spec['path']
if not archive.exists() and 'DT049_DATA' not in os.environ:
    archive = Path(cfg['dataset_zip'])
train_files, test_files, cols, raw = load_hai_split(archive, version=cfg['version'])
saved = json.loads((run/'hai2103'/'data.json').read_text('utf8'))
assert [f['sha256'] for f in raw['files']] == [f['sha256'] for f in saved['files']]
display(train_files[0][1][['time','P1_TIT01','P1_PIT01','P2_SIT01','P3_LIT01','attack']].head())
print(len(cols), 'biến gốc,', len(train_files), 'tệp train và', len(test_files), 'tệp test')""")

    section("3.2. Kiểm tra nhãn và dữ liệu thiếu", """Mỗi đoạn nhãn 1 liên tiếp trong cùng tệp là một sự kiện. Kiểm tra giá trị thiếu trước khi học thống kê chuẩn hóa. Nếu dữ liệu gốc thay đổi, cần kiểm tra lại cách xử lý trước khi dùng trọng số cũ.""", """def show_plot(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=110)
    plt.close(fig)
    display(Image(data=buf.getvalue()))

audit = []
for name, df in train_files + test_files:
    invalid = sum((~np.isfinite(df[k].to_numpy())).sum() for k in cols)
    audit.append([name, len(df), invalid, df.attack.isna().sum(), int(df.attack.sum()),
                  len(find_segments(df.attack.to_numpy()))])
audit = pd.DataFrame(audit, columns=['file','rows','invalid','missing_label','seconds','events'])
display(audit)
assert audit[['invalid','missing_label']].to_numpy().sum() == 0
test_stats = audit[audit.file.str.startswith('test')]
bad = test_stats.seconds.sum()
counts = [test_stats.rows.sum() - bad, bad]
fig, ax = plt.subplots(figsize=(7, 1.8))
bars = ax.barh(['Bình thường','Bất thường'], counts, color=['#246283','#c15732'])
ax.bar_label(bars, labels=[f'{n:,} ({n/sum(counts):.2%})' for n in counts], padding=4)
ax.set(xlim=(0, max(counts)*1.42), title='Số giây trong tập kiểm thử HAI 21.03')
ax.set_xticks([])
show_plot(fig)""")

    section("3.3. Tách dữ liệu và chuẩn hóa", """Mỗi tệp train dành 20% cuối cho validation. Chỉ dùng 80% đầu để loại biến có độ lệch chuẩn ≤ 10⁻⁶ và học StandardScaler. Áp dụng cùng phép biến đổi cho validation và test rồi giới hạn giá trị trong [−10, 10].""", """a, b = split_train_val_chronological(train_files, cols, cfg['val_ratio'])
pre = TimeSeriesPreprocessor().fit(a, cols)
features = pre.active_features
assert features == saved['features']
np.testing.assert_allclose(pre.scaler.mean_, saved['mean'], atol=1e-6)
np.testing.assert_allclose(pre.scaler.scale_, saved['scale'], atol=1e-6)
train_seq = [pre.transform(x) for x in a]
val_seq = [pre.transform(x) for x in b]
test_seq = [pre.transform(df[cols].to_numpy(dtype=np.float32)) for _, df in test_files]
print(len(cols), 'biến gốc →', len(features), 'biến sử dụng')
print('Đã loại', len(pre.dropped_features), 'biến:', ', '.join(pre.dropped_features))
display(pd.DataFrame({'Tập':['Train','Validation','Test'],
                      'Số dòng':[sum(map(len, seq)) for seq in (train_seq,val_seq,test_seq)]}))
k = 'P1_TIT01'
display(pd.DataFrame({'Nhiệt độ gốc':a[0][:5,cols.index(k)],
                      'Sau chuẩn hóa':train_seq[0][:5,features.index(k)]}))
del a, b, train_files""")

    section("3.4. Tạo cửa sổ trượt", """Trong cửa sổ 90 giây, lấy các vị trí 0, 2, …, 88 để dự báo vị trí 89. Khi huấn luyện, hai cửa sổ kế tiếp cách nhau 65 giây. Khi đánh giá, mô hình dự đoán mỗi giây. Cửa sổ không đi qua ranh giới tệp.""", """w = cfg['window_size']
train_ds = SlidingWindowDataset(train_seq, w, cfg['train_stride'])
val_ds = SlidingWindowDataset(val_seq, w, cfg['val_stride'])
x, y = train_ds[0]
print('Train và validation:', len(train_ds), 'và', len(val_ds), 'cửa sổ')
print('Đầu vào', tuple(x.shape), '→ đích', tuple(y.shape))
np.testing.assert_array_equal(x.numpy(), train_seq[0][:w-1:2])
np.testing.assert_array_equal(y.numpy(), train_seq[0][w-1])""")

    section("3.5. Khởi tạo DNN và BiMamba-iTransKAN", "DNN dùng quan sát cuối. Mô hình đề xuất kết hợp đặc trưng thời gian và quan hệ giữa các biến.", """m = cfg['model']
factories = build_model_factories(len(features), len(x), m)
def init_model(key):
    torch.manual_seed(seed)
    np.random.seed(seed)
    return factories[IDS.index(key)][1]()

for key in ['dnn','hybrid']:
    model = init_model(key)
    print(key, sum(p.numel() for p in model.parameters()), 'tham số')
    print(model)
print({k:m[k] for k in ['epochs','batch_size','lr','weight_decay']})""")

    section("3.6. Vòng lặp huấn luyện", "Hàm dưới đây lấy từ src/sota_models.py. AdamW cập nhật trọng số theo MSE. Sau mỗi epoch, mô hình được đánh giá trên validation và giữ lại bộ trọng số có MSE thấp nhất.", inspect.getsource(train_model).strip())
    section("3.7. Huấn luyện hoặc tải checkpoint", "Chế độ mặc định chỉ đọc validation.pt và history.json. Khi huấn luyện lại, kết quả mới nằm trong outputs, tách riêng khỏi benchmark.", """keys = ['dnn','hybrid']
models, histories = {}, {}
if TRAIN:
    work = Path(tempfile.mkdtemp(prefix='hai2103_', dir=root/'outputs'))
    print('Thư mục huấn luyện mới', work)
for key in keys:
    model = init_model(key)
    folder = run/'hai2103'/key/str(seed)
    if TRAIN:
        folder = work/key/str(seed)
        folder.mkdir(parents=True)
        model, hist = train_model(model, train_ds, val_ds, device='cpu', seed=seed,
                                  epochs=m['epochs'], batch_size=m['batch_size'],
                                  lr=m['lr'], weight_decay=m['weight_decay'])
        torch.save(model.state_dict(), folder/'validation.pt')
        (folder/'history.json').write_text(json.dumps(hist), encoding='utf8')
    else:
        model.load_state_dict(torch.load(folder/'validation.pt', map_location='cpu', weights_only=True))
        hist = json.loads((folder/'history.json').read_text())
    models[key], histories[key] = model.eval(), hist
    print(key, 'epoch tốt nhất', 1 + np.argmin(hist['val_loss']))

fig, axes = plt.subplots(1,2,figsize=(9,3),layout='constrained')
for ax, key in zip(axes, keys):
    hist = histories[key]
    for col, label in [('train_loss','Train'), ('val_loss','Validation')]:
        ax.plot(range(1,len(hist[col])+1), hist[col], marker='o', label=label)
    ax.set(title=type(models[key]).__name__, xlabel='Epoch', ylabel='MSE')
    ax.legend()
show_plot(fig)""")

    section("3.8. Dự báo và xác định ngưỡng", """DNN dùng MSE trung bình với ngưỡng cố định. BiMamba-iTransKAN chuẩn hóa sai số từng biến rồi kết hợp 65% trung bình Top-5 và 35% RMS toàn bộ biến. POT ước lượng ngưỡng từ validation. Cảnh báo chỉ bật khi vượt ngưỡng cao đủ 10 giây và tắt khi xuống dưới ngưỡng thấp.

Chế độ nhanh tải các tham số đã hiệu chỉnh. Chế độ đầy đủ tính lại từ validation. Cả hai đều bỏ 89 mẫu đầu mỗi tệp.""", """full = TRAIN or FULL_EVAL
sc = cfg['scoring'] | spec.get('scoring', {})
sequences = test_seq if full else [test_seq[0][:6000]]
labels = [(name, df.drop(columns=cols)) for name, df in test_files]
results, traces = [], {}
for key, mode in [('dnn','static'), ('hybrid','pot')]:
    batch = factories[IDS.index(key)][2]
    errors = residuals(models[key], sequences, w, batch)
    if full:
        validation = residuals(models[key], val_seq, w, batch)
        score, predict, params = calibrate(validation, mode, sc, spec['seconds'])
        metrics, detail, _ = evaluate(labels, errors, validation, features, mode, sc, spec['seconds'], w-1)
        results.append({'model':key, **metrics})
        if TRAIN:
            detail.to_csv(work/key/str(seed)/'events.csv', index=False)
        else:
            ref = r.query("dataset=='hai2103' and model==@key and mode==@mode and seed==@seed").iloc[0]
            np.testing.assert_allclose(metrics['event_f1'], ref.event_f1, atol=1e-6)
        scores, _ = score(errors[0])
        flags = predict(scores)
    else:
        params = json.loads((run/'hai2103'/key/str(seed)/(mode+'.json')).read_text())
        if mode == 'static':
            scores = smooth_causal((errors[0]**2).mean(1), sc['static_smooth_window'])
            flags = (scores > params['high']).astype(int)
        else:
            scaler = StudentizedTopKScorer(sc['topk_sensors'])
            scaler.med_ = np.array(params['median'], dtype=np.float32)
            scaler.scale_ = np.array(params['scale'], dtype=np.float32)
            raw_scores, _ = scaler.score_sequence(errors[0])
            scores = smooth_causal(raw_scores, sc['proposed_smooth_window'])
            pot = EVTPOTThreshold(min_persist_sec=params['persistence_samples'])
            pot.threshold_high_, pot.threshold_low_ = params['high'], params['low']
            flags = pot.predict(scores)
    traces[key] = scores, flags, params
    print(key, 'ngưỡng cao', round(params['high'],4), '·', len(scores), 'dự báo trên tệp đầu')
if full:
    display(pd.DataFrame(results)[['model','accuracy','point_precision','point_recall','point_f1','event_f1','detected_events']])
    if TRAIN:
        pd.DataFrame(results).to_csv(work/'metrics.csv', index=False)""")

    section("3.9. Cảnh báo trên test1.csv", """Vùng cam biểu thị nhãn bất thường. Các điểm đỏ là cảnh báo. Ma trận nhầm lẫn tính theo giây trên đoạn minh họa. Một đoạn nhãn liên tục được phát hiện khi có ít nhất một cảnh báo trùng với đoạn đó.""", """offset = w - 1
truth = test_files[0][1].attack.to_numpy()[offset:6000]
seconds = np.arange(offset, 6000)
fig, axes = plt.subplots(2,1,figsize=(10,4.5),sharex=True,layout='constrained')
for ax, key in zip(axes, keys):
    scores, flags, params = traces[key]
    values, alarm = scores[:len(truth)], flags[:len(truth)].astype(bool)
    ax.plot(seconds, values, color='#135e87', lw=1, label='Điểm bất thường')
    ax.axhline(params['high'], color='#555555', ls='--', label='Ngưỡng cao')
    for start, end in find_segments(truth):
        ax.axvspan(start+offset,end+offset+1,color='orange',alpha=.22)
    ax.scatter(seconds[alarm], values[alarm], s=5, color='#c63420', label='Cảnh báo')
    ax.set_ylabel(type(models[key]).__name__)
    ax.legend(loc='upper right', fontsize=8)
axes[-1].set_xlabel('Giây kể từ đầu test1.csv')
show_plot(fig)
for key, (_, flags, _) in traces.items():
    mat = confusion_matrix(truth, flags[:len(truth)], labels=[0,1])
    assert mat.sum() == len(truth)
    print(key, '·', len(truth), 'giây có dự báo')
    display(pd.DataFrame({'Thực tế':['Bình thường','Bất thường'],
                          'Dự báo bình thường':mat[:,0], 'Dự báo bất thường':mat[:,1]}))""")

    section("3.10. Đối chiếu kết quả chính thức", """Từ đây, số liệu lấy từ runs.csv trên toàn bộ tập test. Bảng thứ nhất dùng cùng Top-K/POT cho cả bảy kiến trúc như slide 15. Bảng thứ hai so sánh hai quy trình như slide 14 và 16. Mỗi tỷ lệ là trung bình của ba seed.""", """names = dict(dnn='DNN', hybrid='BiMamba-iTransKAN', itrans='iTransformer',
             anomaly='Anomaly Transformer', timesnet='TimesNet', tranad='TranAD', patch='PatchTST')
metrics_cols = ['accuracy','point_precision','point_recall','point_f1','event_f1']
pot_rows = r.query("dataset=='hai2103' and mode=='pot'").copy()
assert pot_rows.groupby('model').seed.nunique().eq(3).all()
comparison = pot_rows.groupby('model')[metrics_cols].mean().rename(index=names)
display((100*comparison).round(2).sort_values('event_f1', ascending=False).reset_index())
by_ds = main[main.model.isin(['dnn','hybrid'])].pivot_table(index='dataset',columns='model',values='event_f1')
display((100*by_ds).round(2).rename(columns={'dnn':'DNN · MSE cố định (%)',
    'hybrid':'BiMamba-iTransKAN · Top-K/POT (%)'}).reset_index())
print('PSM · Kiểm tra số sự kiện phát hiện trên từng seed')
display(r.query("dataset=='psm' and model=='dnn'")[['seed','mode','detected_events','total_events','event_f1']])""")


def generate(folder):
    build(folder)
    doc = nb.v4.new_notebook(metadata={"kernelspec":dict(name="python3",display_name="Python 3",language="python")})
    cells = doc.cells
    env = {}

    def section(title, text, code=""):
        cells.append(nb.v4.new_markdown_cell("## "+title+"\n\n"+text))
        if not code:
            return
        outputs = []
        def display(obj):
            if isinstance(obj, pd.DataFrame):
                data = {"text/html":obj.to_html(index=False, float_format=lambda v:f"{v:.4f}"),
                        "text/plain":obj.to_string(index=False)}
            elif isinstance(obj, Image):
                data = {"image/png":base64.b64encode(obj.data).decode("ascii")}
            else:
                raise TypeError(type(obj))
            outputs.append(nb.v4.new_output("display_data",data=data))
        env["display"] = display
        buf = io.StringIO()
        with redirect_stdout(buf):
            exec(code, env)
        if buf.getvalue():
            outputs.append(nb.v4.new_output("stream", name="stdout",text=buf.getvalue()))
        cells.append(nb.v4.new_code_cell(code,outputs=outputs,
                     execution_count=1+sum(c.cell_type=="code" for c in cells)))

    cells.append(nb.v4.new_markdown_cell("# DT049 · Phát hiện bất thường trong hệ thống công nghiệp\n\nLê Vũ Kiệt · 1150080100 · CNPM2\n\nCác kết quả dưới đây chỉ thuộc lần chạy `"+folder.name+"`. Số lượt ở mục 1 cho biết phạm vi đã hoàn thành."))
    section("1. Câu hỏi nghiên cứu","Việc thay cách chấm điểm có giảm báo giả mà vẫn giữ được khả năng phát hiện sớm không? So sánh cùng seed và cùng trọng số trước khi kết luận về kiến trúc.",f"""from pathlib import Path
import json
import pandas as pd
from IPython.display import Image
root = Path.cwd()
if root.name == 'notebooks':
    root = root.parent
run = root / 'outputs/runs/{folder.name}'
cfg = json.loads((run/'manifest.json').read_text('utf8'))['config']
r = pd.read_csv(run/'runs.csv')
main = r[r.benchmark & r.seed.isin(cfg['seeds'])]
print(len(main), '/', 7*len(cfg['datasets'])*len(cfg['seeds']), 'lượt benchmark chính')
print('Thiết bị CPU. Các hàng bổ sung là thí nghiệm đối chứng.')""")
    section("2. Phạm vi so sánh","Paper DNN dùng quan sát gần nhất. Các biến thể dự báo học trên cùng lịch sử. Anomaly Transformer trong dự án không đưa độ lệch giữa hai phân phối attention vào hàm mất mát. Kết quả chỉ mô tả các bản triển khai này. Số liệu khảo sát OpenAlex cũ chưa đủ thông tin truy vấn để kiểm chứng độc lập.")
    section("3. Dữ liệu","Mỗi tệp được chia theo thời gian. Chuẩn hóa và lọc biến hằng chỉ dùng tập huấn luyện. Bỏ 89 mẫu đầu mỗi tệp khỏi hiệu chỉnh và đánh giá.", """for ds in r.dataset.unique():
    meta = json.loads((run/ds/'data.json').read_text('utf8'))
    print(ds, len(meta['features']), 'biến hoạt động')
    display(pd.DataFrame(meta['files'])[['file','rows','attack_events']])""")
    main = env["main"]
    cfg = env["cfg"]
    expected = {(ds, model, seed) for ds in cfg["datasets"]
                for model in ("dnn", "hybrid", "itrans", "anomaly", "tranad", "timesnet", "patch")
                for seed in cfg["seeds"]}
    if (set(main[["dataset", "model", "seed"]].itertuples(index=False, name=None)) == expected
            and len(main) == len(expected) and "hai2103" in cfg["datasets"]):
        workflow(section)
    section("4. Đối chứng Paper DNN","So sánh hai cách chấm điểm trên cùng trọng số. Độ trễ chỉ tính trên các sự kiện phát hiện được.", """fields=['dataset','model','mode','seed','detected_events','event_f1','mean_delay_sec','fpr_events_per_hour']
display(r.loc[r.model=='dnn',fields])""")
    section("5. BiMamba-iTransKAN","Nhánh thời gian dùng RevIN, Bi-Mamba và Fourier-KAN. Nhánh cảm biến có hai khối attention, chỉ khối thứ hai che đường chéo. Cổng học được trộn hai dự báo theo cảm biến. Cửa sổ 90 mẫu cho 45 quan sát lịch sử và một đích dự báo.")
    section("6. Chọn trọng số","Lưu epoch có MSE validation nhỏ nhất trong từng seed. Không dùng nhãn test để chọn mô hình.", """history=[]
for item in r[['dataset','model','seed']].drop_duplicates().itertuples():
    h=json.loads((run/item.dataset/item.model/str(item.seed)/'history.json').read_text())
    loss=h['val_loss']
    history.append([item.dataset,item.model,item.seed,loss.index(min(loss))+1,min(loss)])
display(pd.DataFrame(history,columns=['dataset','model','seed','epoch','val_mse']))""")
    section("7. Đóng góp của cách chấm điểm","So sánh theo hàng để đo tác động của cả quy trình chấm điểm. Khi so sánh kiến trúc, giữ nguyên cách chấm và đối chiếu cùng seed.", """display(r[r.dataset=='hai2103'].pivot_table(index=['model','seed'],columns='mode',values='event_f1').reset_index())
display(pd.read_csv(run/'shared_delay.csv'))""")
    section("8. Benchmark trên HAI 21.03","Bảng chính chỉ dùng cấu hình chuẩn của mỗi mô hình. Hình kèm cả các đối chứng. n là số seed đã hoàn thành.", """display(main.loc[main.dataset=='hai2103',fields])
fig=run/'figures/fig8_sota_benchmark.png'
if fig.exists():
    display(Image(filename=str(fig)))""")
    section("9. Độ ổn định trên ba bộ dữ liệu","Huấn luyện riêng trên từng bộ. Ô chưa có kết quả không được tính là 0. Không xếp hạng chung khi chưa đủ lượt.", """display(main.groupby(['dataset','model']).event_f1.agg(['count','mean','std']).reset_index())
fig=run/'figures/fig9_cross_dataset_stability.png'
if fig.exists():
    display(Image(filename=str(fig)))""")
    section("10. Giải thích cảnh báo","Top-3 đo mức trùng phân hệ khi có nhãn. Online dùng đúng mẫu cảnh báo đầu tiên trong sự kiện, offline dùng cả sự kiện. Hai cách có mẫu số khác nhau và không chứng minh nguyên nhân vật lý.", """display(r[['dataset','model','mode','seed','online_labelled','online_top3','offline_labelled','offline_top3']])""")
    section("11. Kiểm định ghép cặp","Chênh lệch POT trừ tĩnh trên từng seed. Khoảng tin cậy 95% dùng phân phối t. Giá trị p chưa hiệu chỉnh cho nhiều phép thử. Ba seed trên cùng dữ liệu không đại diện cho ba nhà máy độc lập.", """display(pd.read_csv(run/'paired.csv'))""")
    section("12. Kết luận và giới hạn","Event F1 có thể tăng khi mô hình phát ít báo giả hơn nhưng bỏ sót thêm sự kiện. Cần báo cáo đồng thời số phát hiện, thời lượng báo giả và độ trễ trên tập sự kiện chung. Chỉ so sánh các nhóm có đủ seed.", """display(r.groupby(['dataset','model','mode'])[['event_f1','event_f1_1to1','detected_events','mean_delay_sec','fpr_sec_per_hour']].mean().reset_index())""")
    nb.validate(doc)
    dest = Path("notebooks/dt049_final_report.ipynb")
    temp = dest.with_suffix(".tmp")
    nb.write(doc, str(temp))
    temp.replace(dest)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    generate(parser.parse_args().folder)
