"""Apply one documented type-check repair to frozen exporter. No changes to prediction."""
from publish_v234 import D,sha,stamp,save,read,Path,threadpool_limits
def run():
    src=Path('SourceCode/publish_v234.py').resolve()
    frozen=read(D/'freeze.json')
    assert sha(src)==frozen['hashes'][str(src)]
    before='assert np.isfinite(a.values).all()'
    after="assert a.sample_id.notna().all() and np.isfinite(a.drop(columns='sample_id').to_numpy(float)).all()"
    code=src.read_text(encoding='utf-8-sig')
    assert code.count(before)==1
    info=dict(original=sha(src),freeze=sha(D/'freeze.json'),correction=sha(Path(__file__)),before=before,after=after)
    note=D/'export_fix.json'
    if not note.exists():save(note,dict(time=stamp(),**info))
    assert all(read(note)[k]==v for k,v in info.items())
    ns={'__name__':'publish_v234','__file__':str(src)}
    exec(compile(code.replace(before,after),str(src),'exec'),ns)
    ns['export']()
if __name__=='__main__':
    with threadpool_limits(1):run()

