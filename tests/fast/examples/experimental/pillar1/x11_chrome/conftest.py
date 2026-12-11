import sys

from examples.experimental.browser_page.template.build_template import SERVER_DIR
from examples.experimental.pillar1.x11_chrome.templates import GUEST

# the sandbox holds guest/*.py and protocol.py in one directory and imports them by bare name
sys.path[:0] = [str(GUEST), str(SERVER_DIR)]
