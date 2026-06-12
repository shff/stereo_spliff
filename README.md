# Born to dilly dally

Extracts the mono component of the audio.

This is useful to separate instruments, for example: a guitar that is dead center vs guitars that are in L/R. Or to separate mono source from stereo reverb.

It takes about 1-2s per minute on a MacBook M5.

To build

```sh
swiftc -O spliff2.swift -o spliff2
```

To run

```sh
./spliff2 Audio.wav
```

Then it will split.
