"""
Patient requests to the public servers of OpenStreetMap data (Overpass).

These servers are free, shared and often overloaded. When one does not answer, the
other is tried; when none does, the program waits and asks again. Each answer is saved
as soon as it arrives, so nothing is downloaded twice.
"""
import time
from datetime import datetime, timedelta

SERVERS = ["https://overpass-api.de/api", "https://overpass.private.coffee/api"]
WAITS = [30, 60, 120, 300, 600, 600, 600, 600, 600]       # seconds between rounds: almost one hour in total
MAX_WAIT = 900                    # longest wait that a server can ask for
CONNECT_TIMEOUT, ANSWER_TIMEOUT = 15, 240
USER_AGENT = "CogniCity (https://github.com/ADivassonJ/CogniCity)"


class ServerBusy(Exception):
    """The server is overloaded: it may work later."""

    def __init__(self, reason, wait=0):
        super().__init__(reason)
        self.wait = wait


class ServerRefused(Exception):
    """The server does not accept the request: asking again is useless."""


def check_answer(response, *_, **__):
    """
    Stop on any answer that is not complete. OSMnx would wait without saying it, and
    would accept the partial data that a server sends when it runs out of time.
    """
    status = response.status_code
    if status == 429 or status >= 500:
        asked = str(response.headers.get("Retry-After", ""))
        raise ServerBusy(f"error {status}", int(asked) if asked.isdigit() else 0)
    if status >= 400:
        raise ServerRefused(f"error {status}")
    if status == 200:
        try:
            remark = response.json().get("remark", "")
        except (ValueError, AttributeError):
            raise ServerBusy("the answer is not valid data") from None
        if "error" in remark.lower() or "timed out" in remark.lower():
            raise ServerBusy(f"incomplete answer ({remark[:80]})")


def configure(server, cache_folder=None):
    """Settings of OSMnx to use one server."""
    import osmnx as ox

    s = ox.settings
    s.use_cache = cache_folder is not None
    if cache_folder is not None:
        s.cache_folder = str(cache_folder)
    s.overpass_url = server
    s.overpass_rate_limit = False             # the waits are managed here
    s.overpass_settings = "[out:json][timeout:180]{maxsize}"
    s.requests_timeout = (CONNECT_TIMEOUT, ANSWER_TIMEOUT)
    s.requests_kwargs = {"hooks": {"response": check_answer}}
    s.http_user_agent = USER_AGENT


def server_list(own_server=None):
    """The server chosen by the user or, by default, the public ones."""
    if own_server is None:
        return list(SERVERS)
    return [own_server.rstrip("/").removesuffix("/interpreter")]


def ask(servers, request, what, waits=WAITS, sleep=time.sleep):
    """
    Return request(server) from the first server that answers, waiting as long as needed.
    'servers' is a list, and the server that answers goes first in the next request.
    Raise the last problem if there is still no answer after all the waits.
    """
    import requests

    for wait in [*waits, None]:
        problem, asked = None, 0
        for server in list(servers):
            try:
                answer = request(server)
            except ServerRefused as error:
                problem = error
                servers.remove(server)
                print(f"            {what}: {host(server)} does not accept the request ({error}).")
            except (ServerBusy, requests.RequestException) as error:
                problem, asked = error, max(asked, getattr(error, "wait", 0))
                print(f"            {what}: {host(server)} is not available ({reason(error)}).")
            else:
                servers.remove(server)
                servers.insert(0, server)
                return answer
        if wait is None or not servers:
            raise problem
        wait = min(max(wait, asked), MAX_WAIT)
        again = datetime.now() + timedelta(seconds=wait)
        print(f"            Trying again at {again:%H:%M:%S}. You can leave it running, or stop it with Ctrl+C: "
              "what is downloaded is kept.", flush=True)
        sleep(wait)


def host(server):
    return server.split("//")[-1].split("/")[0]


def reason(error):
    import requests

    if isinstance(error, requests.Timeout):
        return "no answer in time"
    if isinstance(error, requests.ConnectionError):
        return "no connection"
    return str(error)[:100]
