# The course is a reference, not a default

ADR 0002 made the course's layout, Compose services, versions, tooling and code this repository's default, and allowed departures only for native Ollama, security and the course's own errors. Held to that rule, ADR 0009 first kept a Langfuse server that loses its security patches weeks later, and an SDK a major behind, only because the course's Week did not move them. The point of this repository is to build what each Week of the course builds, and to build it better. So the course is now a reference. Each Week's features and their order still come from the course, at its tag, but its code, versions, services and tooling are replaced wherever something better is available, such as a maintained release, a supported version or a simpler design. Every difference is still a Deviation recorded in the README with its reason, as ADR 0002 required.

## Considered Options

- **Keep ADR 0002's rule**: rejected because it keeps choices worse than what is available, for fidelity alone, as it nearly did with Langfuse.
- **Leave the course behind**: rejected because the course gives the Weeks their features and their order, and its errors are worth finding and recording.

## Consequences

ADR 0002's rule that the course's code is the default no longer holds. Its other rules stand: security even where it costs fidelity, and every difference recorded in the README, with the course's errors fixed and left in place. Choices made under ADR 0002 stay until a later decision revisits them. A Deviation's reason can now be that something is better, not only that it is safer or that the course is wrong.
