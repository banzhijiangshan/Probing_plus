sending ctrl commands via unix socket...
Traceback (most recent call last):
  File "/opt/conda/bin/probing", line 8, in <module>
    sys.exit(main())
             ^^^^^^
  File "/opt/conda/lib/python3.12/site-packages/probing/cli/__main__.py", line 12, in main
    probing.cli_main(["probing"] + sys.argv[1:])
RuntimeError: error: QueryError: Internal - Execution error: no data found for lazy table
