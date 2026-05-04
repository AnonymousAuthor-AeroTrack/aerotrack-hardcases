from __future__ import annotations

import datetime as dt

from src.aerotrack.fetch import (
    date_prefix,
    key_to_https_url,
    nexrad_key_time_utc,
    parse_s3_list_objects,
    s3_uri_to_bucket_key,
    select_keys_for_window,
)


def test_s3_xml_listing_parser_handles_namespaces() -> None:
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
      <IsTruncated>true</IsTruncated>
      <NextContinuationToken>abc</NextContinuationToken>
      <Contents><Key>2023/04/25/KTLX/KTLX20230425_030102_V06</Key></Contents>
      <Contents><Key>2023/04/25/KTLX/KTLX20230425_030642_V06</Key></Contents>
    </ListBucketResult>"""

    result = parse_s3_list_objects(xml)

    assert result.is_truncated is True
    assert result.next_token == "abc"
    assert len(result.keys) == 2


def test_nexrad_key_selection_filters_time_window() -> None:
    keys = [
        "2023/04/25/KTLX/KTLX20230425_025500_V06",
        "2023/04/25/KTLX/KTLX20230425_030102_V06",
        "2023/04/25/KTLX/KTLX20230425_030642_V06",
        "2023/04/25/KTLX/KTLX20230425_033500_V06",
    ]
    start = dt.datetime(2023, 4, 25, 3, 0, tzinfo=dt.timezone.utc)
    end = dt.datetime(2023, 4, 25, 3, 30, tzinfo=dt.timezone.utc)

    selected = select_keys_for_window(keys, start_utc=start, end_utc=end, max_files=2)

    assert selected == tuple(keys[1:3])
    assert nexrad_key_time_utc(selected[0]) == dt.datetime(2023, 4, 25, 3, 1, 2, tzinfo=dt.timezone.utc)


def test_s3_uri_and_url_helpers() -> None:
    bucket, key = s3_uri_to_bucket_key("s3://unidata-nexrad-level2/2023/04/25/KTLX/")

    assert bucket == "unidata-nexrad-level2"
    assert key == "2023/04/25/KTLX/"
    assert date_prefix("ktlx", dt.datetime(2023, 4, 25, tzinfo=dt.timezone.utc)) == "2023/04/25/KTLX/"
    assert key_to_https_url("2023/04/25/KTLX/KTLX20230425_030102_V06").startswith("https://")
