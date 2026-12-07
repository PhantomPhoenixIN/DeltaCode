"""Mechanically check behavior and vector equality under unchanged helper context."""
import json,time,os
from pathlib import Path
import numpy as np
import behavior
from common import HERE,OUT
from deltacode.controlled import TEMPLATES
from deltacode.pbs import atomic_json,file_digest

def run():
    start=time.monotonic()
    java_bin=Path('/usr/lib/jvm/java-11-openjdk/bin')
    if java_bin.is_dir():os.environ['PATH']=str(java_bin)+os.pathsep+os.environ['PATH']
    domain=json.loads((OUT/'behavior_fixtures.json').read_text())['input_domain']
    original=(behavior.PYTHON_HELPER,behavior.JAVA_HELPER,behavior.HELPER)
    results=[]
    for language in ['c','cpp','java','python']:
        cases=[]
        for name,op in [('sum','+'),('difference','-')]:
            behavior.PYTHON_HELPER=original[0].replace('2*x+y',f'x{op}y')
            behavior.JAVA_HELPER=original[1].replace('2*x+y',f'x{op}y')
            behavior.HELPER=original[2].replace('2*x+y',f'x{op}y')
            values=behavior.execute(language,['mix(x,y)','mix(y,x)'],domain)
            expected=np.array([[x+y if op=='+' else x-y for x,y in domain],
                               [x+y if op=='+' else y-x for x,y in domain]])
            assert np.array_equal(values,expected),(language,name)
            helper=behavior.PYTHON_HELPER if language=='python' else behavior.JAVA_HELPER if language=='java' else behavior.HELPER
            sources=[TEMPLATES[language].replace('EXPR',e) for e in ['mix(x,y)','mix(y,x)']]
            if language=='java':sources=[s.replace('class Test {','class Test {'+helper) for s in sources]
            else:sources=[helper+s for s in sources]
            features=behavior.vectors(*sources,language)
            diff=np.flatnonzero(values[0]!=values[1]);witness=None
            if len(diff):
                k=int(diff[0]);witness={'input':domain[k],'before':int(values[0,k]),'after':int(values[1,k])}
            cases.append({'name':name,'before':sources[0],'after':sources[1],'witness':witness,
                          'differing_inputs':len(diff),'features':features})
        equality={key:bool(np.array_equal(cases[0]['features'][key],cases[1]['features'][key]))
                  for key in ['legacy','relational','l0','l1','l2','l3','l4','l5']}
        results.append({'language':language,'cases':cases,'equal_vectors':equality})
        print(language,equality,flush=True)
    atomic_json(OUT/'next_revision/unchanged_context_diagnostic.json',{'rows':results,'inputs_per_endpoint':len(domain),
        'runtime_seconds':time.monotonic()-start,'protocol_sha256':file_digest(Path(__file__).with_name('context_diagnostic_protocol.json')),
        'scope':'authored bounded-domain challenge; independent arithmetic references, sandboxed execution; not pooled into312 templates'})

if __name__=='__main__':run()
