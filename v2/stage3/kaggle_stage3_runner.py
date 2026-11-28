# Stage 3 Kaggle runner -- paste as ONE notebook cell. Needs the private dataset
# made from reports/v2_stage3/kaggle_bundle/physbdd_stage3_bundle.zip added as input.
# Runs v2/stage3/s3_extract.py on all 90 models (CPU is enough) and zips the
# features to /kaggle/working/stage3_features.zip for download into the local repo.
import glob, hashlib, json, os, shutil, subprocess, sys, zipfile

hits = glob.glob('/kaggle/input/**/v2/stage3/s3_extract.py', recursive=True)
if not hits:  # the zip was not auto-extracted by Kaggle: extract it ourselves
    zips = glob.glob('/kaggle/input/**/*.zip', recursive=True)
    assert zips, 'bundle not found under /kaggle/input -- add the dataset to this notebook'
    zipfile.ZipFile(zips[0]).extractall('/kaggle/working/bundle')
    hits = ['/kaggle/working/bundle/v2/stage3/s3_extract.py']
script = hits[0]
root = os.path.dirname(os.path.dirname(os.path.dirname(script)))
print('bundle root:', root)
env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS=str(os.cpu_count() or 2))
subprocess.run([sys.executable, script, '--root', root, '--out', '/kaggle/working/features'], env=env, check=True)
idx = json.load(open('/kaggle/working/features/index.json'))
print('models scored:', len(idx))
shutil.make_archive('/kaggle/working/stage3_features', 'zip', '/kaggle/working/features')
z = '/kaggle/working/stage3_features.zip'
print('OUTPUT', z, os.path.getsize(z), 'bytes sha256', hashlib.sha256(open(z, 'rb').read()).hexdigest())
import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__, 'cpus', os.cpu_count())
