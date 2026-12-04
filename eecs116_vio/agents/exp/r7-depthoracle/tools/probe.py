import sys, zipfile
from viobench.tools.datasets.storage import read_episode
e = read_episode(sys.argv[1], frames='none')
print(e.channels, e.config if not callable(e.config) else '', e.resolution)
print([n for n in zipfile.ZipFile(sys.argv[1]).namelist()][:20])
