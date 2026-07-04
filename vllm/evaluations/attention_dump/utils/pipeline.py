from .config import Config
from .runner import Runner
from .post_processor import PostProcessor
from .plotter import Plotter


class Pipeline:
    def __init__(self, config: Config, dp_rank: int = 0) -> None:
        """
        Initialize Pipeline.

        Args:
            config: Configuration object
            dp_rank: Data parallel rank to process for post-processing and plotting (default: 0)
        """
        self.config = config
        self.dp_rank = dp_rank

    def execute(self) -> None:
        """Execute pipeline stages based on configuration."""
        if "run" in self.config.pipeline_stages:
            Runner(self.config).run()
        if "post_process" in self.config.pipeline_stages:
            PostProcessor(self.config, dp_rank=self.dp_rank).process()
        if "plot" in self.config.pipeline_stages:
            Plotter(self.config, dp_rank=self.dp_rank).plot()

    # Keep backward compatibility methods
    def execute_all(self):
        """Deprecated: Use execute() instead."""
        self.run()
        self.post_process()
        self.plot()

    def run(self) -> None:
        """Run attention dump generation stage."""
        Runner(self.config).run()

    def post_process(self) -> None:
        """Run post-processing stage."""
        PostProcessor(self.config, dp_rank=self.dp_rank).process()

    def plot(self) -> None:
        """Run plotting stage."""
        Plotter(self.config, dp_rank=self.dp_rank).plot()