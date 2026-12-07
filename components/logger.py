from pathlib import Path

class Logger:
    def __init__(self, log: bool=True, output_dir: Path=Path(".")):
        self.log = log
        self.file: Path = Path(output_dir, "logs.txt")

        # Make sure output file exists (also its parents)
        self.file.parent.mkdir(parents=True, exist_ok=True)


    def print(self, messages: list[str], log: bool | None = None) -> None:
        if isinstance(messages, str):
            messages = [messages]
        for message in messages:
            print(message)

        should_log = self.log if log is None else log
        if should_log:
            with open(self.file, 'a', encoding="utf-8") as f:
                f.write("\n")
                for message in messages:
                    f.write(message + "\n")
        