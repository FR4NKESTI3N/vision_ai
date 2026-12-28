"""Runs the api in one process with one event loop."""

import socket

import uvicorn

from ocr_pipeline.api.app import create_app
from ocr_pipeline.api.streams import Streams
from ocr_pipeline.config import Settings
from ocr_pipeline.telemetry import configure_logging

# Linux grows the receive buffer of a fast connection to more than 1 MB, and it
# counts towards the container's memory limit. With 50 uploads at once that
# alone was over 80 MB. A fixed size stops the growth. Linux doubles this value
# for its own overhead. The cost, calculated: one upload over a long distance
# (100 ms round trip) gets 1 MB/s at best.
RECEIVE_BUFFER_BYTES = 64 * 1024


class Server(uvicorn.Server):
    """Tells the open streams to end before uvicorn starts to wait for them."""

    async def shutdown(
        self, sockets: list[socket.socket] | None = None
    ) -> None:
        streams: Streams = self.config.app.state.services.streams  # type: ignore[union-attr]
        streams.stop()
        await super().shutdown(sockets)


def create_server(settings: Settings) -> Server:
    return Server(
        uvicorn.Config(
            create_app(settings),
            host=settings.host,
            port=settings.api_port,
            loop="uvloop",
            http="httptools",
            log_config=None,
            access_log=False,
            # Longer than clients keep an idle connection. Otherwise a request
            # could be sent just as we close it.
            timeout_keep_alive=75,
            # For what does not end by itself: uploads in progress and clients
            # that do not read.
            timeout_graceful_shutdown=2,
        )
    )


def listen(server: Server) -> socket.socket:
    listener = server.config.bind_socket()
    # Connections inherit this from the listening socket.
    listener.setsockopt(
        socket.SOL_SOCKET, socket.SO_RCVBUF, RECEIVE_BUFFER_BYTES
    )
    return listener


def main() -> None:
    settings = Settings()
    configure_logging("api", settings.log_level)
    server = create_server(settings)
    server.run(sockets=[listen(server)])
