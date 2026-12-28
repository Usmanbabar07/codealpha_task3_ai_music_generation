
import random
from pathlib import Path

import numpy as np
import pretty_midi
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping


# ---------------- CONFIGURATION ----------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "midi"
OUTPUT_DIR = BASE_DIR / "output"

SEQUENCE_LENGTH = 50
GENERATED_NOTES = 120
EPOCHS = 50
BATCH_SIZE = 64
TEMPERATURE = 0.8
RANDOM_SEED = 42

tf.keras.utils.set_random_seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ---------------- MIDI DATA COLLECTION ----------------

def collect_midi_files():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    files = list(DATA_DIR.glob("*.mid"))
    files += list(DATA_DIR.glob("*.midi"))

    if not files:
        raise FileNotFoundError(
            f"No MIDI files found in: {DATA_DIR}\n"
            "Please add your MIDI training files."
        )

    print(f"Found {len(files)} MIDI file(s).")
    return files


# ---------------- DATA PREPROCESSING ----------------

def extract_notes(midi_files):
    all_notes = []

    for file_path in midi_files:
        try:
            midi = pretty_midi.PrettyMIDI(str(file_path))

            for instrument in midi.instruments:
                if instrument.is_drum:
                    continue

                notes = sorted(
                    instrument.notes,
                    key=lambda note: note.start
                )

                pitches = [note.pitch for note in notes]
                all_notes.extend(pitches)

            print(f"Processed: {file_path.name}")

        except Exception as error:
            print(f"Skipped {file_path.name}: {error}")

    if len(all_notes) <= SEQUENCE_LENGTH:
        raise ValueError(
            "Not enough notes found. Add more valid MIDI files."
        )

    return np.array(all_notes, dtype=np.int32)


# ---------------- CREATE TRAINING SEQUENCES ----------------

def prepare_training_data(notes):
    inputs = []
    targets = []

    for index in range(len(notes) - SEQUENCE_LENGTH):
        inputs.append(notes[index:index + SEQUENCE_LENGTH])
        targets.append(notes[index + SEQUENCE_LENGTH])

    X = np.array(inputs, dtype=np.int32)
    y = np.array(targets, dtype=np.int32)

    print(f"Training examples: {len(X)}")

    return X, y


# ---------------- BUILD LSTM MODEL ----------------

def build_model():
    model = models.Sequential([
        layers.Input(shape=(SEQUENCE_LENGTH,)),
        layers.Embedding(input_dim=128, output_dim=64),
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(128),
        layers.Dropout(0.2),
        layers.Dense(128, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()
    return model


# ---------------- TRAIN MODEL ----------------

def train_model(model, X, y):
    callbacks = [
        EarlyStopping(
            monitor="loss",
            patience=5,
            restore_best_weights=True
        )
    ]

    print("\nTraining LSTM model...")

    model.fit(
        X,
        y,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model.save(OUTPUT_DIR / "music_model.keras")

    print("Model training completed and saved.")


# ---------------- GENERATE MUSIC ----------------

def sample_note(probabilities, temperature):
    probabilities = np.asarray(probabilities).astype("float64")

    probabilities = np.log(
        np.maximum(probabilities, 1e-8)
    ) / temperature

    probabilities = np.exp(
        probabilities - np.max(probabilities)
    )

    probabilities /= np.sum(probabilities)

    return np.random.choice(
        len(probabilities),
        p=probabilities
    )


def generate_notes(model, training_notes):
    seed = list(training_notes[-SEQUENCE_LENGTH:])
    generated = []

    print("\nGenerating new music...")

    for _ in range(GENERATED_NOTES):
        sequence = np.array(
            [seed[-SEQUENCE_LENGTH:]],
            dtype=np.int32
        )

        prediction = model.predict(
            sequence,
            verbose=0
        )[0]

        next_note = sample_note(
            prediction,
            TEMPERATURE
        )

        generated.append(int(next_note))
        seed.append(int(next_note))

    return generated


# ---------------- CONVERT NOTES TO MIDI ----------------

def save_as_midi(notes):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    midi = pretty_midi.PrettyMIDI(
        initial_tempo=120
    )

    piano = pretty_midi.Instrument(
        program=pretty_midi.instrument_name_to_program(
            "Acoustic Grand Piano"
        )
    )

    current_time = 0.0
    note_duration = 0.35
    gap = 0.05

    for pitch in notes:
        note = pretty_midi.Note(
            velocity=90,
            pitch=int(pitch),
            start=current_time,
            end=current_time + note_duration
        )

        piano.notes.append(note)

        current_time += note_duration + gap

    midi.instruments.append(piano)

    output_file = OUTPUT_DIR / "generated_music.mid"
    midi.write(str(output_file))

    print(f"\nMusic saved successfully: {output_file}")


# ---------------- MAIN PROGRAM ----------------

def main():
    print("=" * 45)
    print("       AI MUSIC GENERATION SYSTEM")
    print("=" * 45)

    try:
        midi_files = collect_midi_files()

        notes = extract_notes(midi_files)

        X, y = prepare_training_data(notes)

        model = build_model()

        train_model(model, X, y)

        generated = generate_notes(model, notes)

        save_as_midi(generated)

        print("\nProject completed successfully!")

    except Exception as error:
        print(f"\nERROR: {error}")


if __name__ == "__main__":
    main()
    
