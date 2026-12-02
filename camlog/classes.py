"""The specialist's class list, without importing PyTorch.

``camlog.synth.render`` (which needs torch) re-exports these names; numpy-only modules such as
``camlog.calibration report`` import them from here so that they run without the ``model`` extra.
"""
from __future__ import annotations

from cameralogbench import taxonomy

NOT_LOG = taxonomy.NOT_LOG
# every option with a published formula (D-Log M has none) + "not Log"
LOG_CLASSES = [o for o in taxonomy.OPTION_SET_CURVE_EXT2
               if o not in (taxonomy.NOT_LOG, taxonomy.UNDETERMINED, "dji_dlogm")]
CLASSES = LOG_CLASSES + [NOT_LOG]
