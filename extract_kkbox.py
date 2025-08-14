import os, glob, py7zr
os.makedirs(r"data/kkbox", exist_ok=True)
for z in glob.glob(r"data/kkbox/*.7z"):
    print("Extracting", z)
    with py7zr.SevenZipFile(z, mode="r") as archive:
        archive.extractall(path=r"data/kkbox")
print("Done.")