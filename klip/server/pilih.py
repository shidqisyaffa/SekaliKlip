"""Jendela pemilih berkas bawaan sistem, dijalankan di proses tersendiri."""

from __future__ import annotations


def main() -> None:
    import tkinter
    from tkinter import filedialog

    akar = tkinter.Tk()
    akar.withdraw()
    akar.attributes("-topmost", True)
    pilihan = filedialog.askopenfilename(
        parent=akar, title="Pilih video untuk SekaliKlip",
        filetypes=[("Video", "*.mp4 *.mkv *.webm *.mov *.m4v *.avi *.ts *.mts *.m2ts *.flv "
                             "*.wmv *.mpg *.mpeg"), ("Semua berkas", "*.*")],
    )
    akar.destroy()
    print(pilihan or "")


if __name__ == "__main__":
    main()
