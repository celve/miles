# Stand-ins test_verify shares with the X11 Chrome session's tests and LIN-3778's desktop judge tests.
from ..cua_synth.test_desktop import guest  # noqa: F401
from .test_verify import desktop_box  # noqa: F401
from .x11_chrome.test_session import sandbox, webharbor  # noqa: F401
