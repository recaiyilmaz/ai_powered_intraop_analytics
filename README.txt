1- Extracts the segmentation info using the YOLOv12 and SAM2 segmentation
2- Extracts the metrics using the segmentation data
3- Puts the metrics info together for each procedure into a single file (based on procedure_id)
4- Averages the data 5fps and keeps the sellar phase only (based on the info in PTS data for sellar QA.xlsx)
5- Generates the postprocedural metrics.
6- Runs the correlation analysis on the extracted postprocedural metrics vs the outcome data.