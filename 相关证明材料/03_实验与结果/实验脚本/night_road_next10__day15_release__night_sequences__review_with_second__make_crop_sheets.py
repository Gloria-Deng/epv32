from pathlib import Path
import csv
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'review_with_second' / 'candidate_crops'
OUT.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader((ROOT / 'annotations_candidate.csv').open(encoding='utf-8-sig')))
font = ImageFont.load_default(size=20)
by_image = {}
for r in rows:
    by_image.setdefault(r['image_id'], []).append(r)
for image_id, items in by_image.items():
    im = Image.open(ROOT / 'raw_frames' / f'{image_id}.jpg').convert('RGB')
    sheet = Image.new('RGB', (1200, ((len(items)+3)//4)*190), (20,20,20))
    d = ImageDraw.Draw(sheet)
    for i, r in enumerate(items):
        x1,y1,x2,y2 = map(int, (r['x1'],r['y1'],r['x2'],r['y2']))
        pad = 35
        crop = im.crop((max(0,x1-pad),max(0,y1-pad),min(1280,x2+pad),min(720,y2+pad)))
        crop.thumbnail((285,145))
        px = (i%4)*300 + (300-crop.width)//2
        py = (i//4)*190 + 35
        sheet.paste(crop, (px,py))
        cx,cy = x1-pad if x1-pad>0 else 0, y1-pad if y1-pad>0 else 0
        scale = min(285/(x2-x1+2*pad),145/(y2-y1+2*pad))
        bx = px+(x1-cx)*scale; by = py+(y1-cy)*scale
        d.rectangle((bx,by,bx+(x2-x1)*scale,by+(y2-y1)*scale),outline=(255,210,0),width=2)
        d.text(((i%4)*300+8,(i//4)*190+5), f"{r['annotation_id']} {r['evaluation_class']} ({x1},{y1},{x2},{y2})", fill='white', font=font)
    sheet.save(OUT / f'{image_id}_crops.jpg', quality=95)
print(f'wrote {len(by_image)} crop sheets to {OUT}')
