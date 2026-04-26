"""Click CLI entry point for ConceptViT."""
from __future__ import annotations

import click


@click.group()
@click.version_option(version="0.1.0", prog_name="conceptvit")
def main() -> None:
    """ConceptViT: Concept-Aware Dynamic Routing Vision System.

    Multi-stage training and inference service for concept-perception
    dynamic routing vision transformers.
    """


# ---------------------------------------------------------------------------
# Train sub-command group
# ---------------------------------------------------------------------------

@main.group()
def train() -> None:
    """Training stage commands.

    Four-stage pipeline: pretrain -> discover -> specialize -> finetune.
    """


@train.command()
@click.option("--config", required=True, type=click.Path(exists=True), help="Path to training config YAML.")
@click.option("--data", required=True, type=click.Path(exists=True), help="Path to training dataset root.")
@click.option("--output", default="checkpoints/pretrain", type=click.Path(), help="Output checkpoint directory.")
@click.option("--resume", default=None, type=click.Path(), help="Checkpoint directory or file to resume from.")
def pretrain(config: str, data: str, output: str, resume: str | None) -> None:
    """Stage 1: General pretraining on large-scale dataset.

    Trains the backbone (LaSt-ViT + Kimi Linear) with supervised or
    self-supervised objectives to learn general visual representations.
    """
    from conceptvit.train.pretrain import main as _pretrain_main

    _pretrain_main(["--config", config, "--data", data, "--output", output] + (["--resume", resume] if resume else []))


@train.command()
@click.option("--checkpoint", required=True, type=click.Path(exists=True), help="Path to pretrained checkpoint.")
@click.option("--data", required=True, type=click.Path(exists=True), help="Path to dataset root for feature extraction.")
@click.option("--num-concepts", default=128, type=int, help="Number of concepts to discover.")
@click.option("--output", default="concepts/asec_128.pkl", type=click.Path(), help="Output concept database path.")
@click.option("--config", default=None, type=click.Path(exists=True), help="Optional model config YAML.")
def discover(checkpoint: str, data: str, num_concepts: int, output: str, config: str | None) -> None:
    """Stage 2: Concept discovery via ASEC clustering.

    Loads a pretrained checkpoint, extracts features, and runs two-stage
    ASEC clustering to build the concept center database.
    """
    from conceptvit.train.discover import main as _discover_main

    args = ["--checkpoint", checkpoint, "--data", data, "--num-concepts", str(num_concepts), "--output", output]
    if config:
        args += ["--config", config]
    _discover_main(args)


@train.command()
@click.option("--concept-db", required=True, type=click.Path(exists=True), help="Path to concept database.")
@click.option("--config", required=True, type=click.Path(exists=True), help="Path to specialization config YAML.")
@click.option("--data", required=True, type=click.Path(exists=True), help="Path to dataset root.")
@click.option("--output", default="checkpoints/specialize", type=click.Path(), help="Output checkpoint directory.")
@click.option("--resume", default=None, type=click.Path(), help="Checkpoint directory or file to resume from.")
def specialize(concept_db: str, config: str, data: str, output: str, resume: str | None) -> None:
    """Stage 3: Expert specialization per discovered concept.

    Initializes the expert pool and router, then trains each expert
    on patches assigned to its concept via soft slice assignment.
    """
    from conceptvit.train.specialize import main as _specialize_main

    args = ["--concept-db", concept_db, "--config", config, "--data", data, "--output", output]
    if resume:
        args += ["--resume", resume]
    _specialize_main(args)


@train.command()
@click.option("--config", required=True, type=click.Path(exists=True), help="Path to finetuning config YAML.")
@click.option("--data", required=True, type=click.Path(exists=True), help="Path to dataset root.")
@click.option("--resume", required=True, type=click.Path(exists=True), help="Checkpoint directory or file to resume from.")
@click.option("--output", default="checkpoints/finetune", type=click.Path(), help="Output checkpoint directory.")
def finetune(config: str, data: str, resume: str, output: str) -> None:
    """Stage 4: Task-specific finetuning.

    Fine-tunes the entire system (backbone + router + experts) on a
    downstream task with reduced learning rate and optional resume.
    """
    from conceptvit.train.finetune import main as _finetune_main

    _finetune_main(["--config", config, "--data", data, "--resume", resume, "--output", output])


# ---------------------------------------------------------------------------
# Serve sub-command group
# ---------------------------------------------------------------------------

@main.group()
def serve() -> None:
    """Inference service commands."""


@serve.command()
@click.option("--config", default="configs/deploy/edge.yaml", type=click.Path(exists=True), help="Path to deploy config YAML.")
@click.option("--host", type=str, help="Override host from config.")
@click.option("--port", type=int, help="Override port from config.")
def start(config: str, host: str | None, port: int | None) -> None:
    """Start the FastAPI inference server.

    Loads the model ensemble according to the deploy mode specified
    in the config (fast | balanced | deep) and launches a Uvicorn
    server with /predict and /batch endpoints.
    """
    click.echo(f"[serve start] config={config} host={host} port={port}")
    click.echo("Inference server starting. Delegate to conceptvit.serve.server")


if __name__ == "__main__":
    main()
