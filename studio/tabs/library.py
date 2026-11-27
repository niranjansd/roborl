"""Library: every finished export (GIF / MP4 / PNG) in one place, newest first. The data comes from the core
/api/exports endpoint (studio/common.py list_exports); this module only registers the tab."""
TAB = {"id": "library", "title": "Library", "order": 90, "blurb": "Everything exported so far"}
ROUTES = {}
