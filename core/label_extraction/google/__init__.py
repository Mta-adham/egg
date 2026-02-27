import gspread
from oauth2client.service_account import ServiceAccountCredentials
from core.label_extraction.constants import credentials
import pandas as pd


class GoogleSpreadSheet:
    def __init__(self):
        self.scopes = [
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive",
        ]
        self.credentials = credentials
        self.creds = ServiceAccountCredentials.from_json_keyfile_name(
            filename=credentials["hoi"]["secret_path"],
            scopes=self.scopes,  # type: ignore
        )
        self.client = gspread.authorize(self.creds)  # type: ignore

    def get_worksheet_data(
        self, worksheet_name: str, sheet_id: str, header: int | None = None
    ):
        sheet = self.client.open_by_key(sheet_id)
        worksheet = sheet.worksheet(worksheet_name)
        data = worksheet.get_all_values()
        if header is None:
            df = pd.DataFrame(data)
        else:
            df = pd.DataFrame(data[header + 1 :], columns=data[header])
        return df
