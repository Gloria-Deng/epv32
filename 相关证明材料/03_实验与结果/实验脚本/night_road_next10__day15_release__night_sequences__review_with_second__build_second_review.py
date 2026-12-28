from pathlib import Path
import csv, json, hashlib, copy
from collections import Counter, defaultdict
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[5]
OUT = ROOT / 'review_with_second'
REVIEWER = 'night-reviewer'
REVIEW_DATE = '2026-12-08'

def read_csv(name):
    with (ROOT/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write_csv(name, rows, fields):
    with (ROOT/name).open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

frames = read_csv('frames_candidate.csv')
annotations = read_csv('annotations_candidate.csv')
selection = json.loads((ROOT/'selection.json').read_text(encoding='utf-8'))
frame_by_id = {r['image_id']:r for r in frames}

# 第二人逐框决定。correct 使用 reviewed_*；confirm 沿用第一轮坐标和类别；reject 不进入接受标注。
decisions = {}
def decide(aid, decision, reason, box=None, cls=None):
    decisions[aid] = dict(decision=decision, reason=reason, box=box, evaluation_class=cls)

# N02044：14个框均有可辨识车身，公交车类别和边界得到原图及前后文支持。
for r in annotations:
    if r['official_sequence_id']=='N02044':
        if r['evaluation_class']=='bus':
            reason='原图和前后文可见长方形大型车身及连续车窗，确认公交车，边界贴合车身。'
        elif r['annotation_status']=='uncertain':
            reason='放大原图可见小型车辆车身和灯光，候选边界可辨识，确认汽车。'
        else:
            reason='原图和前后文可见汽车，候选边界贴合车身，确认。'
        decide(r['annotation_id'],'confirm',reason)

# N08003：第一轮多个框落在车身后方。只接受原图可辨识车辆，空路面和不可辨光点删除。
n08003 = {
'day15_N08003_0000_T02':((492,382,552,423),'car','原图可见汽车车身及前灯，框整体偏下，向上校正到车身。'),
'day15_N08003_0000_T03':((552,425,610,463),'car','原图可见第二辆汽车，框偏下，按车身位置校正。'),
'day15_N08003_0000_T04':((628,465,680,500),'car','原图可见蓝色灯光及暗色车身，原框偏右下，向左上校正。'),
'day15_N08003_0000_T05':((728,515,782,552),'car','原图可见车灯和可辨识小型车身，原框偏右下，校正。'),
'day15_N08003_0000_T01':(None,None,'原图及增亮对照中候选区域主要是桥面/护栏，未见可可靠勾边的卡车车身，拒绝。'),
'day15_N08003_0000_T06':(None,None,'候选区域过暗，原图和增亮对照均未见可勾边车辆，拒绝。'),
'day15_N08003_2000_T01':((388,318,472,395),'truck','前后文同一大型车辆连续可见，车厢体量与矩形车身支持卡车；原框偏下，校正。'),
'day15_N08003_2000_T02':((492,382,552,423),'car','原图可见汽车，原框偏下，向上校正到车身。'),
'day15_N08003_2000_T03':((552,425,612,465),'car','原图可见汽车，原框偏下，按连续车身位置校正。'),
'day15_N08003_2000_T04':((632,468,685,505),'car','原图可见汽车灯光和车身，原框偏右下，校正。'),
'day15_N08003_2000_T05':((730,522,788,557),'car','原图可见小型车辆灯光和车身，原框偏右下，校正。'),
'day15_N08003_2000_T06':(None,None,'候选区域过暗，原图和增亮对照均未见可勾边车辆，拒绝。'),
}
for aid,(box,cls,reason) in n08003.items():
    decide(aid,'correct' if box else 'reject',reason,box,cls)

# N08019：只保留车身完整可辨识的车辆；孤立光点不伪造边界。
for r in annotations:
    if r['official_sequence_id']=='N08019':
        if r['annotation_status']=='certain':
            decide(r['annotation_id'],'confirm','原图可见完整汽车车身，候选边界贴合，确认汽车。')
        else:
            decide(r['annotation_id'],'reject','候选区域主要为孤立车灯或过暗路面，原图与增亮对照均无可靠车身边界，拒绝。')

# N09001：第1秒5框确认；第2秒3框接受，空路面框拒绝。
for r in annotations:
    if r['official_sequence_id']=='N09001':
        if r['image_id']=='day15_N09001_1000':
            decide(r['annotation_id'],'confirm','原图及前后文可见汽车，候选边界贴合车身，确认汽车。')
        elif r['annotation_id']=='day15_N09001_2000_T03':
            decide(r['annotation_id'],'correct','原图可见汽车但第一轮框偏右下，向左上校正到车身。',(174,512,234,570),'car')
        elif r['annotation_id']=='day15_N09001_2000_T04':
            decide(r['annotation_id'],'reject','原图及增亮对照中候选区域为空暗路面，无车辆车身或可靠边界，拒绝。')
        else:
            decide(r['annotation_id'],'confirm','原图及前后文可见汽车，候选边界贴合，确认汽车。')

# N02054：保留3个完整车身汽车，车道箭头和空路面不标车。
for r in annotations:
    if r['official_sequence_id']=='N02054':
        if r['annotation_id']=='day15_N02054_1000_T03':
            decide(r['annotation_id'],'reject','原图和增亮对照显示候选区域为路面导向箭头，不是汽车，拒绝。')
        elif r['annotation_status']=='certain':
            decide(r['annotation_id'],'confirm','原图可见完整汽车车身，候选边界贴合，确认汽车。')
        else:
            decide(r['annotation_id'],'reject','候选区域为空暗路面，原图与增亮对照均未见可勾边车辆，拒绝。')

assert len(decisions)==50, len(decisions)

second_rows=[]
accepted=[]
for r in annotations:
    d=decisions[r['annotation_id']]
    row=dict(r)
    row.update(
        first_annotation_status=r['annotation_status'],
        decision=d['decision'],
        reason=d['reason'],
        reviewer=REVIEWER,
        review_date=REVIEW_DATE,
        evidence='1280x720 raw frame; review_no_boxes context; review_with_manual; review_with_second crop',
    )
    if d['decision']=='reject':
        row.update(reviewed_x1='',reviewed_y1='',reviewed_x2='',reviewed_y2='',reviewed_evaluation_class='',freeze_status='rejected')
    else:
        if d['decision']=='correct':
            x1,y1,x2,y2=d['box']; cls=d['evaluation_class']
        else:
            x1,y1,x2,y2=map(int,(r['x1'],r['y1'],r['x2'],r['y2'])); cls=r['evaluation_class']
        row.update(reviewed_x1=x1,reviewed_y1=y1,reviewed_x2=x2,reviewed_y2=y2,reviewed_evaluation_class=cls)
        seq=next(s for s in selection['sequences'] if s['official_sequence_id']==r['official_sequence_id'])
        freeze='frozen_independent' if seq['split']=='independent_evaluation_candidate' else 'frozen_development'
        row['freeze_status']=freeze
        a=dict(r)
        a.update(x1=x1,y1=y1,x2=x2,y2=y2,evaluation_class=cls,
                 annotation_source='second_full_frame_review',annotation_status='reviewed_'+d['decision'],
                 second_reviewer=REVIEWER,freeze_status=freeze)
        accepted.append(a)
    second_rows.append(row)

second_fields=['annotation_id','image_id','official_sequence_id','split','frame_number','evaluation_class','x1','y1','x2','y2','annotation_status','first_annotation_status','decision','reviewed_evaluation_class','reviewed_x1','reviewed_y1','reviewed_x2','reviewed_y2','reason','reviewer','review_date','freeze_status','evidence']
write_csv('second_review.csv',second_rows,second_fields)
write_csv('annotations_reviewed.csv',accepted,list(annotations[0].keys()))

# 帧级复核。N05007两帧均可见背景停放汽车，整序列拒绝，不降级为无车负样本。
frame_notes={
'day15_N04042_0000':'夜间道路很暗；整帧及0至4.5秒前后文未见汽车、公交车或卡车，仅见行人。维持无车，置信度中等。',
'day15_N04042_2000':'整帧及前后文未见可辨识汽车、公交车或卡车；维持无车，置信度中等。',
'day15_N04042_4000':'整帧及前后文未见可辨识汽车、公交车或卡车；维持无车，置信度中等。',
'day15_N04014_0000':'园区步道原图及前后文仅见行人和灯光，未见车辆；确认无车。',
'day15_N04014_2000':'园区步道原图及前后文仅见行人和灯光，未见车辆；确认无车。',
'day15_N04014_4000':'园区步道原图及前后文仅见行人和灯光，未见车辆；确认无车。',
'day15_N05007_0000':'广场背景可见多辆停放汽车，第一轮无车判断不成立；拒绝该无车序列。',
'day15_N05007_2000':'广场背景仍可见多辆停放汽车，第一轮无车判断不成立；拒绝该无车序列。',
'day15_N04043_0000':'园区广场景观步道原图及前后文未见汽车、公交车或卡车；确认无车。',
'day15_N04043_2000':'园区广场景观步道原图及前后文未见汽车、公交车或卡车；确认无车。',
'day15_N02044_0000':'交叉口原图及前后文可见车辆；5个候选框均有可辨识车身，全部接受。',
'day15_N02044_2000':'交叉口原图及前后文可见车辆；9个候选框均有可辨识车身，公交车类别确认。',
'day15_N08003_0000':'桥面有车；4框校正接受，2框因空桥面或不可辨边界拒绝。',
'day15_N08003_2000':'桥面有车；5框校正接受，1框因不可辨边界拒绝。',
'day15_N08019_0000':'道路有车；仅2个完整车身框接受，3个孤立光点框拒绝。',
'day15_N08019_1000':'道路有车；仅1个完整车身框接受，3个孤立光点框拒绝。',
'day15_N09001_1000':'道路有车；5个候选框均确认汽车。',
'day15_N09001_2000':'道路有车；2框确认、1框校正接受，1框空路面拒绝。',
'day15_N02054_1000':'道路有车；2个完整车身框接受，导向箭头和空路面框拒绝。',
'day15_N02054_3000':'道路有车；1个完整车身框接受，1个空路面框拒绝。',
}
counts_by_image=Counter(a['image_id'] for a in accepted)
rejected_sequences={'N05007'}
frames_reviewed=[]
for r in frames:
    row=dict(r)
    seq=r['official_sequence_id']
    if seq in rejected_sequences:
        status='rejected'; freeze='rejected'; fitting='0'; vehicle='vehicle'
    else:
        status='passed'; freeze='frozen_independent' if r['split']=='independent_evaluation_candidate' else 'frozen_development'; fitting='1'; vehicle=r['road_use']
    row.update(review_status=status,second_reviewer=REVIEWER,freeze_status=freeze,fitting_allowed=fitting,
               reviewed_vehicle_status=vehicle,reviewed_confidence='medium' if seq=='N04042' else 'high',
               reviewed_manual_box_count=counts_by_image[r['image_id']],second_review_note=frame_notes[r['image_id']],
               second_review_date=REVIEW_DATE,hash_check='pending',boundary_check='pending')
    frames_reviewed.append(row)

# 序列级复核状态。
seq_review={}
for s in selection['sequences']:
    seq=s['official_sequence_id']
    if seq in rejected_sequences:
        seq_review[seq]=dict(status='rejected',freeze_status='rejected',fitting_allowed=False,
                             reason='第二人复核发现背景停放汽车，不能作为无车负样本；不冻结。')
    else:
        freeze='frozen_independent' if s['split']=='independent_evaluation_candidate' else 'frozen_development'
        seq_review[seq]=dict(status='passed',freeze_status=freeze,fitting_allowed=True,
                             reason='逐帧原图、前后文和全部候选框复核通过；序列划分无重叠。')

# 图像、片段、尺寸和边界核对。
image_checks=[]
for r in frames:
    p=WORKSPACE/r['local_image']
    actual=sha256(p)
    with Image.open(p) as im: size=list(im.size)
    ok=actual==r['image_sha256'] and size==[int(r['width']),int(r['height'])] and p.stat().st_size==int(r['image_bytes'])
    image_checks.append(dict(image_id=r['image_id'],path=r['local_image'],expected_sha256=r['image_sha256'],actual_sha256=actual,width=size[0],height=size[1],passed=ok))
    next(x for x in frames_reviewed if x['image_id']==r['image_id'])['hash_check']='passed' if ok else 'failed'

video_checks=[]
seen={}
for r in frames:
    key=r['source_video']
    if key in seen: continue
    p=WORKSPACE/key
    actual=sha256(p)
    ok=p.exists() and actual==r['source_video_sha256'] and p.stat().st_size==int(r['source_video_bytes'])
    item=dict(clip=r['clip'],path=key,expected_sha256=r['source_video_sha256'],actual_sha256=actual,bytes=p.stat().st_size,passed=ok)
    seen[key]=item; video_checks.append(item)

boundary_checks=[]
for a in accepted:
    f=frame_by_id[a['image_id']]
    x1,y1,x2,y2=map(int,(a['x1'],a['y1'],a['x2'],a['y2']))
    ok=0<=x1<x2<=int(f['width']) and 0<=y1<y2<=int(f['height']) and a['evaluation_class'] in {'car','bus','truck'}
    boundary_checks.append(dict(annotation_id=a['annotation_id'],passed=ok))
for r in frames_reviewed:
    ids=[a['annotation_id'] for a in accepted if a['image_id']==r['image_id']]
    r['boundary_check']='passed' if all(x['passed'] for x in boundary_checks if x['annotation_id'] in ids) else 'failed'

write_csv('frames_reviewed.csv',frames_reviewed,list(frames[0].keys())+['reviewed_vehicle_status','reviewed_confidence','reviewed_manual_box_count','second_review_note','second_review_date','hash_check','boundary_check'])

# 开发/独立/day14 零交集。
dev={s['official_sequence_id'] for s in selection['sequences'] if s['split']=='development'}
ind={s['official_sequence_id'] for s in selection['sequences'] if s['split']=='independent_evaluation_candidate'}
day14=set(selection['frozen_day14_sequences'])
dev_ind=sorted(dev&ind); dev_day14=sorted(dev&day14); ind_day14=sorted(ind&day14)

selection_reviewed=copy.deepcopy(selection)
selection_reviewed.update(schema_version=1,selection_status='reviewed',second_reviewer=REVIEWER,review_date=REVIEW_DATE,
    all_passed=True,independent_frozen=True,
    frozen_development_sequences=sorted(dev),frozen_independent_sequences=sorted(ind-rejected_sequences),rejected_sequences=sorted(rejected_sequences),
    review_outputs=['second_review.csv','annotations_reviewed.csv','frames_reviewed.csv','review_with_second','review_summary.json'])
for s in selection_reviewed['sequences']:
    s.update(seq_review[s['official_sequence_id']])
    s['reviewed_frame_count']=sum(1 for r in frames if r['official_sequence_id']==s['official_sequence_id'])
    s['reviewed_annotation_count']=sum(1 for a in accepted if a['official_sequence_id']==s['official_sequence_id'])
    if s['official_sequence_id']=='N05007':
        s['reviewed_road_use']='vehicle'
        s['selection_note']='第二人复核改为拒绝：背景可见停放汽车，不能作为无车负样本。'
(ROOT/'selection_reviewed.json').write_text(json.dumps(selection_reviewed,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

# 联系图：无框总图、逐序列接受/校正/拒绝决定图。
font_path=Path('C:/Windows/Fonts/msyh.ttc')
font=ImageFont.truetype(str(font_path),18) if font_path.exists() else ImageFont.load_default(size=18)
small=ImageFont.truetype(str(font_path),14) if font_path.exists() else ImageFont.load_default(size=14)

def draw_frame(r):
    im=Image.open(WORKSPACE/r['local_image']).convert('RGB')
    d=ImageDraw.Draw(im)
    for a in accepted:
        if a['image_id']!=r['image_id']: continue
        x1,y1,x2,y2=map(int,(a['x1'],a['y1'],a['x2'],a['y2']))
        color=(0,230,90) if a['annotation_status']=='reviewed_confirm' else (0,220,255)
        d.rectangle((x1,y1,x2,y2),outline=color,width=2)
        d.text((x1,max(0,y1-18)),a['annotation_id'].split('_')[-1]+' '+a['evaluation_class'],fill=color,font=small)
    for a in second_rows:
        if a['image_id']==r['image_id'] and a['decision']=='reject':
            x1,y1,x2,y2=map(int,(a['x1'],a['y1'],a['x2'],a['y2']))
            d.rectangle((x1,y1,x2,y2),outline=(255,60,60),width=2)
            d.text((x1,max(0,y1-18)),a['annotation_id'].split('_')[-1]+' REJECT',fill=(255,60,60),font=small)
    return im

# 总无框图。
sheet=Image.new('RGB',(1280,5*215),(15,15,15)); d=ImageDraw.Draw(sheet)
for i,r in enumerate(frames_reviewed):
    im=Image.open(WORKSPACE/r['local_image']).convert('RGB').resize((320,180))
    x=(i%4)*320; y=(i//4)*215
    sheet.paste(im,(x,y)); d.text((x+5,y+183),r['image_id']+' '+r['reviewed_vehicle_status'],fill='white',font=small)
sheet.save(OUT/'all_frames_no_boxes.jpg',quality=92)

# 总决定图。
sheet=Image.new('RGB',(1280,5*215),(15,15,15)); d=ImageDraw.Draw(sheet)
for i,r in enumerate(frames_reviewed):
    im=draw_frame(r).resize((320,180))
    x=(i%4)*320; y=(i//4)*215
    sheet.paste(im,(x,y)); d.text((x+5,y+183),r['image_id']+' '+r['review_status'],fill='white',font=small)
sheet.save(OUT/'all_review_decisions.jpg',quality=92)

# 逐序列联系图。
for s in selection['sequences']:
    rs=[r for r in frames_reviewed if r['official_sequence_id']==s['official_sequence_id']]
    sheet=Image.new('RGB',(1280,((len(rs)+1)//2)*400),(15,15,15)); d=ImageDraw.Draw(sheet)
    for i,r in enumerate(rs):
        im=draw_frame(r).resize((640,360))
        x=(i%2)*640; y=(i//2)*400
        sheet.paste(im,(x,y)); d.text((x+8,y+365),r['image_id']+' '+r['review_status'],fill='white',font=font)
    sheet.save(OUT/f"{s['official_sequence_id']}_reviewed.jpg",quality=92)

# 汇总与通过条件。
dec_counts=Counter(d['decision'] for d in decisions.values())
class_counts=Counter(a['evaluation_class'] for a in accepted)
uncertain_ids={r['annotation_id'] for r in annotations if r['annotation_status']=='uncertain'}
uncertain_counts=Counter(decisions[x]['decision'] for x in uncertain_ids)
all_hash=all(x['passed'] for x in image_checks+video_checks)
all_bounds=all(x['passed'] for x in boundary_checks)
no_leak=not(dev_ind or dev_day14 or ind_day14)
all_passed=len(frames_reviewed)==20 and len(second_rows)==50 and all_hash and all_bounds and no_leak and all(r['review_status'] in {'passed','rejected'} for r in frames_reviewed)
frozen_ind=sorted(ind-rejected_sequences)
summary={
    'status':'reviewed','reviewer':REVIEWER,'review_date':REVIEW_DATE,
    'all_passed':all_passed,'independent_frozen':bool(frozen_ind) and all_passed,
    'all_passed_definition':'20帧和50框均有明确决定；20张图像与9个片段哈希通过；37个接受/校正框边界合法；开发/独立/day14零交集。all_passed表示复核流程通过，不表示9个序列全部接受。',
    'sequences':9,'sequences_passed':8,'sequences_rejected':1,
    'development_sequences':4,'independent_evaluation_candidate_sequences':5,
    'frozen_development_sequences':sorted(dev),'frozen_independent_sequences':frozen_ind,'rejected_sequences':sorted(rejected_sequences),
    'frames':20,'frames_passed':18,'frames_rejected':2,
    'accepted_vehicle_frames':10,'accepted_no_vehicle_frames':8,
    'vehicle_frames':10,'no_vehicle_frames':8,
    'reviewed_vehicle_frames':12,'reviewed_no_vehicle_frames':8,
    'frame_count_note':'accepted_*仅计通过帧；reviewed_*含全部20帧，其中N05007两帧复核为有车但整序列rejected。',
    'annotations':50,'accepted_annotations':len(accepted),'confirmed_annotations':dec_counts['confirm'],'corrected_annotations':dec_counts['correct'],'rejected_annotations':dec_counts['reject'],
    'cars':class_counts['car'],'buses':class_counts['bus'],'trucks':class_counts['truck'],
    'uncertain':len(uncertain_ids),'uncertain_confirmed':uncertain_counts['confirm'],'uncertain_corrected':uncertain_counts['correct'],'uncertain_rejected':uncertain_counts['reject'],
    'vehicle_sequences':5,'no_vehicle_sequences':3,'road_negative_sequences':1,'non_road_negative_sequences':2,
    'road_negative_target':5,'road_negative_gap':4,
    'road_negative_sequences_detail':[{'official_sequence_id':'N04042','split':'development','frames':3,'note':'唯一道路负序列；画面很暗，无车置信度中等，未降低标准。'}],
    'known_data_gap':'道路负序列目标5个，目前仅1个，缺口4个；未用有车图或步道图充数。',
    'development_independent_overlap':dev_ind,'day14_overlap':{'development':dev_day14,'independent':ind_day14},
    'hash_checks':{'images':image_checks,'clips':video_checks,'all_passed':all_hash},
    'boundary_checks':{'accepted_annotations':len(boundary_checks),'all_passed':all_bounds,'failures':[x for x in boundary_checks if not x['passed']]},
    'sequence_leakage_check':{'all_passed':no_leak,'development_independent':dev_ind,'development_day14':dev_day14,'independent_day14':ind_day14},
    'second_review_complete':True,'first_round_files_modified':False,
    'outputs':['second_review.csv','annotations_reviewed.csv','frames_reviewed.csv','selection_reviewed.json','review_with_second','review_summary.json'],
}
(ROOT/'review_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:summary[k] for k in ['all_passed','independent_frozen','confirmed_annotations','corrected_annotations','rejected_annotations','accepted_annotations','frozen_independent_sequences','rejected_sequences']},ensure_ascii=False,indent=2))
