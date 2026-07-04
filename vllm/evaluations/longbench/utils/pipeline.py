from .config import Config
from .runner import Runner
from .post_processor import PostProcessor
from .plotter import Plotter

class Pipeline:
    def __init__(self, config: Config) -> None:
        self.config = config

    def execute(self) -> None:
        if "run" in self.config.pipeline_stages:
            Runner(self.config).run()
        if "post_processed" in self.config.pipeline_stages:
            PostProcessor(self.config).process()
        if "plot" in self.config.pipeline_stages:
            Plotter(self.config).plot()
