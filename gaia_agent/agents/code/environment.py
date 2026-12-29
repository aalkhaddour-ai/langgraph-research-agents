"""Share task-local setup between direct Python, the code writer and offline replay."""

from ...tools.failures import ToolFailure
from .execution import Recording, package_key


class TaskEnvironment:
    """Track only sandbox state. Never inspect the host or pass its settings into Python."""

    def __init__(self, workspace):
        self.workspace = workspace
        self.recording = Recording(workspace.wheels)
        self.installed = {}
        self.capabilities = {}
        self.generation = 0  # A dependency change can make a failed snippet runnable.

    def snippet_key(self, request):
        """A different program may create an input, even if it later reports an error."""
        return request, self.generation, len(self.recording.steps)

    def reset(self):
        """Discard scratch files, running processes, dependencies and stale probes."""
        self.workspace.close()
        self.recording.reset()
        self.installed.clear()
        self.capabilities.clear()
        self.generation += 1

    def remember(self, pins):
        """Record actual versions, including transitive dependencies."""
        self.installed.update((package_key(p), p.partition("==")[2]) for p in pins)

    def install(self, packages):
        """Install only missing or changed requirements in the isolated workspace."""
        missing = [p for p in packages if package_key(p) not in self.installed
                   or ("==" in p and self.installed[package_key(p)] != p.partition("==")[2])]
        if not missing:
            return []
        pins = self.workspace.install(missing)
        self.remember(pins)
        self.capabilities.clear()
        self.generation += 1
        return pins

    def manage(self, step):
        """Setup requests are explicit actions and never evidence about the task."""
        if step.action == "inspect_environment":
            status = self.workspace.inspect(modules=step.modules or [], commands=step.commands or [])
            return dict(status, installed=self.installed, network=False)
        if step.action == "reset_environment":
            self.reset()
            return {"reset": True, "message": "Scratch files and installed packages discarded."}
        if step.action != "install_packages" or not step.packages:
            raise ToolFailure("invalid_dependency", "Supply distribution names in packages.")
        pins = self.install(step.packages)
        if pins:
            self.recording.setup.append(pins)
        return {"installed": pins, "already_satisfied": not pins}

    def run(self, code, files):
        """Preserve direct snippets as well as programs that depend on their files."""
        return self.recording.run(self.workspace, code, files, [], direct=True)
