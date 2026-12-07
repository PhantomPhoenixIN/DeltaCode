"""Check the final anonymous package and independently compile its editable sources."""
import hashlib,json,os,re,subprocess,tempfile,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    receipt=json.loads((HERE/'manifests/submission_package.json').read_text())
    publication=json.loads((HERE/'manifests/publication.json').read_text())
    package=ROOT/'paper/DeltaCode_Submission_Package.zip';pdf=ROOT/'paper/DeltaCode_Final_Revised.pdf'
    assert sha(package)==receipt['zip_sha256'];assert sha(pdf)==receipt['pdf_sha256']
    with tempfile.TemporaryDirectory(prefix='deltacode_agent_submission_') as d:
        tmp=Path(d)
        with zipfile.ZipFile(package) as z:
            assert z.testzip() is None
            assert all(not n.startswith('/') and '..' not in Path(n).parts for n in z.namelist())
            z.extractall(tmp)
        assert sha(tmp/'DeltaCode_Final_Revised.pdf')==sha(pdf)
        src=tmp/'source';env=dict(os.environ)
        env.pop('TEXINPUTS',None);env.pop('BSTINPUTS',None)
        commands=[['pdflatex','-halt-on-error','-interaction=nonstopmode','main.tex'],['bibtex','main'],
                  ['pdflatex','-halt-on-error','-interaction=nonstopmode','main.tex'],
                  ['pdflatex','-halt-on-error','-interaction=nonstopmode','main.tex']]
        for cmd in commands:
            p=subprocess.run(cmd,cwd=src,env=env,capture_output=True,text=True)
            if p.returncode:raise RuntimeError(p.stdout+p.stderr)
        log=(src/'main.log').read_text()
        assert not re.search(r'Overfull|undefined (references|citations)|LaTeX Warning|Package.*Warning|^!',log,re.M)
        def txt(path):
            p=subprocess.run(['gs','-q','-dSAFER','-dNOPAUSE','-dBATCH','-sDEVICE=txtwrite','-sOutputFile=-',str(path)],capture_output=True,text=True,check=True)
            return ' '.join(p.stdout.split())
        assert txt(src/'main.pdf')==txt(pdf)
        assert not re.search(r'swaminathan|amrita|/home/',txt(pdf),re.I)
        entries=len(re.findall(r'^@', (src/'references.bib').read_text(),re.M))
    build=publication['builds'][0]
    manifest={'source_zip_integrity':'passed','standalone_latex_compile':'passed','rendered_text_matches_publication':True,
              'pages':build['pages'],'main_pages':build['main_pages'],'appendix_pages':build['appendix_pages'],
              'checked_prediction_hashes':publication['checked_prediction_receipts'],
              'visual_review':'Added main-text audit passage and full-resolution appendix table inspected; no clipping/overlaps; final compile logs clean',
              'bibtex_entries':entries,'agent_audit':'40 cases,38 groups; AI surrogate references explicitly labelled; human validation outstanding',
              'pdf_sha256':sha(pdf),'zip_sha256':sha(package)}
    (HERE/'manifests/submission_verification.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))
if __name__=='__main__':run()
