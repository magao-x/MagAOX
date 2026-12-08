'''Typed columns generated from members of JSONB fields in the per-event-code tables

Each entry maps an event code to ``field.member`` paths in its schema.  ``xtelemdb setup`` adds a
stored generated column for each, named with ``_`` in place of ``.`` (e.g. ``roi_w``) and typed
from the schema.  Enum members are stored as TEXT, since logdump prints their identifiers.
'''

DERIVED_COLUMNS: dict[str, list[str]] = {
    "telem_stdcam": [
        "roi.xcen", "roi.ycen", "roi.w", "roi.h", "roi.xbin", "roi.ybin",
        "tempCtrl.temp", "tempCtrl.setpt",
        "shutter.state",
    ],
}
