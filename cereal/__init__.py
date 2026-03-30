import os
import capnp
from importlib.resources import as_file, files

capnp.remove_import_hook()

with as_file(files("cereal")) as fspath:
  CEREAL_PATH = fspath.as_posix()
  imports = [CEREAL_PATH]
  log = capnp.load(os.path.join(CEREAL_PATH, "log.capnp"), imports=imports)
  car = capnp.load(os.path.join(CEREAL_PATH, "car.capnp"), imports=imports)
  custom = capnp.load(os.path.join(CEREAL_PATH, "custom.capnp"), imports=imports)
