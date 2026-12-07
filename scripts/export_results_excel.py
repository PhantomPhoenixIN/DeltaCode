#!/usr/bin/env python3
"""Export every inventoried result to indexed, streaming Excel workbooks."""
import argparse,csv,hashlib,json,math,re,sys,time,zipfile
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape
import numpy as np
import pyarrow.parquet as pq
import pyarrow as pa

LIMIT=350000
CELL_LIMIT=32767
INVALID=re.compile('[\x00-\x08\x0b\x0c\x0e-\x1f]')

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()

def js(v):
 return json.dumps(v,ensure_ascii=False,separators=(',',':'),default=lambda x:x.item() if isinstance(x,np.generic) else str(x))

def col(n):
 s=''
 while n>=0:s=chr(65+n%26)+s;n=n//26-1
 return s

def textcell(value,address):
 value=INVALID.sub(lambda m:'_x%04X_'%ord(m[0]),value)
 return '<c r="'+address+'" t="inlineStr"><is><t xml:space="preserve">'+escape(value)+'</t></is></c>'

def cell(v,address):
 if v is None:return '<c r="'+address+'"/>'
 if isinstance(v,np.generic):v=v.item()
 if isinstance(v,bool):return '<c r="'+address+'" t="b"><v>'+str(int(v))+'</v></c>'
 if isinstance(v,(int,float)) and (not isinstance(v,float) or math.isfinite(v)) and not(isinstance(v,int) and abs(v)>9007199254740991):
  return '<c r="'+address+'"><v>'+str(v)+'</v></c>'
 if isinstance(v,(list,dict,tuple)):v=js(v)
 elif not isinstance(v,str):v=str(v)
 return textcell(v,address)

class Book:
 def __init__(self,path):
  self.path=path;self.z=zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True);self.sheets=[];self.sources=[];self.rows=0;self.long=[]
 def sheet(self,headers,rows,source):
  number=len(self.sheets)+1;name=f'R{number:04}';count=0
  with self.z.open(f'xl/worksheets/sheet{number}.xml','w') as f:
   f.write(b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews><sheetFormatPr defaultColWidth="20"/><sheetData>')
   for n,values in enumerate(__import__('itertools').chain([headers],rows),1):
    if n>1048576:raise ValueError('Excel row limit exceeded')
    fields=[]
    for j,v in enumerate(values):
     if j>=16384:raise ValueError('Excel column limit exceeded')
     if isinstance(v,(dict,list,tuple)):v=js(v)
     if isinstance(v,str) and len(v)>CELL_LIMIT:
      parts=[v[k:k+30000] for k in range(0,len(v),30000)];key=len(self.long)+1
      for k,part in enumerate(parts,1):self.long.append([key,name,n,col(j),k,len(parts),part])
      v=f'@LONG_CELL:{key}:see_LongCells'
     fields.append(cell(v,f'{col(j)}{n}'))
    f.write(('<row r="'+str(n)+'">'+''.join(fields)+'</row>').encode('utf-8'))
    count=n
   f.write(b'</sheetData></worksheet>')
  self.sheets.append(name);self.sources.append([name,source,count-1,len(headers)]);self.rows+=count-1
  return name,count-1
 def close(self):
  source_rows=list(self.sources)
  if self.long:
   data=self.long;self.long=[];self.sheet(['cell_id','sheet','excel_row','column','chunk','chunks','text'],iter(data),'LongCells: concatenated text preserves full values')
   self.sheets[-1]='LongCells'
  self.sheet(['worksheet','source','data_rows','columns'],iter(source_rows),'Workbook source index');self.sheets[-1]='Index'
  names=self.sheets
  self.z.writestr('[Content_Types].xml','<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'+''.join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(1,len(names)+1))+'</Types>')
  self.z.writestr('_rels/.rels','<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
  self.z.writestr('xl/workbook.xml','<?xml version="1.0"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'+''.join(f'<sheet name="{name}" sheetId="{i}" r:id="rId{i}"/>' for i,name in enumerate(names,1))+'</sheets></workbook>')
  self.z.writestr('xl/_rels/workbook.xml.rels','<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+''.join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1,len(names)+1))+'</Relationships>')
  self.z.close()

def flatten(value,path='$'):
 if isinstance(value,dict) and value:
  for k,v in value.items():yield from flatten(v,path+'/'+str(k).replace('~','~0').replace('/','~1'))
 elif isinstance(value,list) and value and any(isinstance(x,dict) for x in value):
  for i,v in enumerate(value):yield from flatten(v,path+'/'+str(i))
 else:yield [path,js(value),type(value).__name__]

def number(v):
 if re.fullmatch(r'-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?',v or ''):
  if len(v.replace('-','').split('.')[0])>15 and '.' not in v:return v
  try:return float(v) if any(x in v for x in '.eE') else int(v)
  except ValueError:pass
 return v

def tables(p,prediction_only=False):
 suffix=p.suffix.lower()
 if suffix in ['.csv','.tsv']:
  f=p.open(newline='',encoding='utf-8-sig');reader=csv.reader(f,delimiter='\t' if suffix=='.tsv' else ',');header=next(reader,[])
  try:yield header,([number(x) for x in row] for row in reader),'tabular'
  finally:f.close()
 elif suffix=='.parquet':
  file=pq.ParquetFile(p)
  columns=[c for c in file.schema_arrow.names if c=='predicted' or 'probability' in c] if prediction_only else file.schema_arrow.names
  def rows():
   offset=0
   for batch in file.iter_batches(batch_size=4096,use_threads=False,columns=columns):
    d=batch.to_pydict()
    for values in zip(*[d[k] for k in batch.schema.names]):
     yield [offset,*values] if prediction_only else values
     offset+=1
  yield (['case_index']+columns if prediction_only else columns),rows(),('predictions_join_shared_metadata' if prediction_only else 'tabular')
 elif suffix=='.json':
  with p.open() as f:value=json.load(f)
  yield ['json_pointer','exact_json_value','value_type'],flatten(value),'json_records'
 elif suffix=='.jsonl':
  def rows():
   with p.open() as f:
    for n,line in enumerate(f):
     if line.strip():
      for pointer,value,kind in flatten(json.loads(line)):yield [n,pointer,value,kind]
  yield ['record','json_pointer','exact_json_value','value_type'],rows(),'json_records'
 elif suffix=='.npz':
  with np.load(p,allow_pickle=False) as data:
   # Embeddings and sparse design matrices are frozen computation inputs, not outcome tables.
   catalog=[]
   for name in data.files:
    a=data[name];catalog.append([name,str(a.shape),str(a.dtype),a.size,'original NPZ retained in the release'])
   yield ['array','shape','dtype','elements','storage'],iter(catalog),'binary_array_catalog'
   if any('embedding' in name for name in data.files) or p.name=='selected_lexical.npz':return
   if sum(data[name].size for name in data.files)>10000000:return
   for name in data.files:
    a=data[name]
    if a.dtype.hasobject:continue
    if a.ndim==0:yield ['value'],iter([[a.item()]]),'array:'+name
    elif a.ndim==1:yield ['index','value'],([i,v] for i,v in enumerate(a)),'array:'+name
    else:
     a=a.reshape(len(a),-1)
     if a.shape[1]>16000:continue
     yield ['row']+[f'v{i}' for i in range(a.shape[1])],([i,*r] for i,r in enumerate(a)),'array:'+name

def run():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--inventory',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 inventory=json.loads(args.inventory.read_text());index=[];duplicates={};book=None;book_number=0;start=time.monotonic();sheets=[];resume_index=0
 checkpoint=args.out/'checkpoint.json'
 previous=json.loads(checkpoint.read_text()) if checkpoint.exists() else None
 if previous:
  if previous['inventory_sha256']!=sha(args.inventory):raise ValueError('Inventory changed; use a different output directory')
  index=previous['index'];book_number=previous['book_number'];resume_index=previous['source_index']
  duplicates={r['sha256']:{k:r.get(k) for k in ['exports','shared_metadata_key','shared_metadata_exports']} for r in index}
 for old in args.out.glob('results_*.xlsx'):
  if int(old.stem.split('_')[1])>book_number:old.unlink()
 def close():
  nonlocal book,sheets
  if book:
   book.close();sheets=[];book=None
 def openbook():
  nonlocal book,book_number
  if book is None:
   book_number+=1;book=Book(args.out/f'results_{book_number:04}.xlsx')
 metadata=previous['metadata'] if previous else {}
 def emit(header,rows,label,kind):
  source=iter(rows);part=0;output=[]
  while True:
   if book and (book.rows>=LIMIT or len(book.sheets)>=40):close()
   openbook();capacity=max(1,min(10000 if any(x in header for x in ['program_before','program_after','files']) else 100000,LIMIT-book.rows));batch=list(__import__('itertools').islice(source,capacity))
   if not batch and part:break
   part+=1;sheet,count=book.sheet(header,iter(batch),label+' ['+kind+f', part{part}]')
   output.append({'workbook':book.path.name,'sheet':sheet,'rows':count,'kind':kind})
   if len(batch)<capacity:break
  return output
 for n,entry in enumerate(inventory,1):
  if n<=resume_index:continue
  if not entry.get('excel'):continue
  path=args.root/entry['path'];digest=entry['sha256']
  if digest in duplicates:
   previous=duplicates[digest];index.append({**entry,'excel_status':'duplicate: identical bytes',**previous});continue
  output=[];shared=None;prediction_only=False
  if path.suffix=='.parquet':
   columns=pq.ParquetFile(path).schema_arrow.names
   if 'predicted' in columns:
    prediction_only=True;base=[c for c in columns if c!='predicted' and 'probability' not in c]
    t=pq.read_table(path,columns=base,use_threads=False).combine_chunks().replace_schema_metadata(None)
    buffer=pa.BufferOutputStream()
    with pa.ipc.new_stream(buffer,t.schema) as w:w.write_table(t)
    shared=hashlib.sha256(buffer.getvalue().to_pybytes()).hexdigest()
    if shared not in metadata:
     d=t.to_pydict();metadata[shared]=emit(['case_index']+base,([i,*r] for i,r in enumerate(zip(*[d[c] for c in base]))),'Shared sample metadata '+shared,'shared_metadata')
  for header,rows,kind in tables(path,prediction_only):output+=emit(header,rows,entry['path'],kind)
  exported={'exports':output,'shared_metadata_key':shared,'shared_metadata_exports':metadata.get(shared)}
  duplicates[digest]=exported;index.append({**entry,'excel_status':'exported',**exported})
  if n%50==0:
   close()
   state={'inventory_sha256':sha(args.inventory),'source_index':n,'book_number':book_number,'metadata':metadata,'index':index}
   temporary=checkpoint.with_suffix('.partial');temporary.write_text(json.dumps(state));temporary.replace(checkpoint)
   (args.out/'progress.json').write_text(json.dumps({'source_index':n,'files':len(index),'workbooks':book_number,'seconds':time.monotonic()-start}));print(f'Excel: source {n}/{len(inventory)}, {book_number} workbooks',flush=True)
 close()
 (args.out/'excel_manifest.json').write_text(json.dumps(index,indent=2))
 b=Book(args.out/'RESULTS_INDEX.xlsx');b.sheet(['source','sha256','status','workbook','sheet','rows','kind','shared_metadata_workbook_and_sheet'],([r['path'],r['sha256'],r['excel_status'],e['workbook'],e['sheet'],e['rows'],e['kind'],'; '.join(x['workbook']+':'+x['sheet'] for x in (r.get('shared_metadata_exports') or []))] for r in index for e in r['exports']),'Complete source-to-workbook mapping');b.close()
 summary={'source_files':len(index),'workbooks':book_number+1,'data_rows':sum(e['rows'] for r in index if r['excel_status']=='exported' for e in r['exports']),'seconds':time.monotonic()-start,'prediction_layout':'Prediction sheets join to shared metadata by zero-based case_index. The manifest links every source to both sheets; this removes duplicated sample identifiers without dropping any result.', 'binary_cache_policy':'Frozen embedding and large sparse matrix values remain in original lossless formats; each NPZ is catalogued in Excel. Outcome tables, per-example predictions, JSON records and small arrays are exported.','precision':'Native originals are authoritative; nested JSON retains exact text. Excel numeric cells follow Excel double precision; long text is split losslessly in LongCells.'};(args.out/'excel_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':run()
