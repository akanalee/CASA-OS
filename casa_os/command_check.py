"""Check of the commands of the laboratory specification against the capabilities reported by the
instruments through SiLA 2."""

import json
import numbers


class CommandCheck:

    def __init__(self, endpoints, machine_stage):
        from laboratories.common.sila.sdl_sila.generated.client import Client

        clients = {
            u: Client(h, p, root_certs=c).SDLInstrument for (u, (h, p, c)) in endpoints.items()
        }
        self.operations = {
            u: set(json.loads(c.SupportedOperationTypes.get())) for (u, c) in clients.items()
        }
        self.parameters = {u: json.loads(c.SupportedParameters.get()) for (u, c) in clients.items()}
        missing = sorted((u for u in machine_stage if u not in clients))
        unsupported = sorted(
            (u for (u, s) in machine_stage.items() if u in clients and s not in self.operations[u])
        )
        if missing or unsupported:
            raise RuntimeError(
                "the instruments do not provide the commands of the laboratory specification: not connected %s, operation not supported %s"
                % (missing, unsupported)
            )
        self.units = sorted(machine_stage)
        self.checked = set()

    def check_parameters(self, experiment_id, params):
        if experiment_id in self.checked:
            return
        for unit in self.units:
            for name, spec in self.parameters[unit].items():
                if name not in params:
                    raise ValueError(
                        "%s: parameter %s of %s was not supplied" % (experiment_id, name, unit)
                    )
                v = params[name]
                if isinstance(v, bool) or not isinstance(v, numbers.Real):
                    raise ValueError("%s: parameter %s is not a number" % (experiment_id, name))
                if not float(spec["low"]) - 1e-09 <= float(v) <= float(spec["high"]) + 1e-09:
                    raise ValueError(
                        "%s: parameter %s = %g is outside [%g, %g] permitted by %s"
                        % (experiment_id, name, v, spec["low"], spec["high"], unit)
                    )
        self.checked.add(experiment_id)

    def wrap(self, parameters_for):

        def checked(experiment_id):
            params = parameters_for(experiment_id)
            if params:
                self.check_parameters(experiment_id, params)
            return params

        return checked
