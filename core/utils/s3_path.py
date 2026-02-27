import s3fs


class S3Path:
    def __init__(self, path: str):
        if not path.startswith("s3://"):
            raise ValueError("Path must start with 's3://'")
        self.path = path

    def __truediv__(self, other: str):
        # Concatenate paths using "/"
        if self.path.endswith("/"):
            return S3Path(self.path + other)
        return S3Path(self.path + "/" + other)

    def __str__(self):
        # Return the path as a string
        return self.path

    def as_posix(self):
        # Dummy method. Just to be called in the same way as pathlib.Path.as_posix
        return self.path

    def mkdir(self, parents=True, exist_ok=True):
        # Dummy method. Just to be called in the same way as pathlib.Path.mkdir
        return None

    def exists(self):
        # Check if the path exists in S3
        return s3fs.S3FileSystem().exists(self.path)

    def get_parent(self):
        # Return the parent directory as an S3Path object
        parent_path = self.path.rstrip("/").rsplit("/", 1)[0]
        # Ensure 's3://' is preserved for root
        if parent_path == "s3:":
            parent_path = "s3://"
        return S3Path(parent_path)

    def __repr__(self):
        # Return a string representation of the S3Path object
        return self.path

    @property
    def name(self):
        # Return the last file or folder name in the path
        return self.path.rstrip("/").rsplit("/", 1)[-1]

    @property
    def parent(self):
        return self.get_parent()

    @property
    def stem(self) -> str:
        """
        The final path component, without its suffix.
        Mimics pathlib.Path.stem.
        """
        name = self.name
        if "." in name:
            return name.rsplit(".", 1)[0]
        return name
