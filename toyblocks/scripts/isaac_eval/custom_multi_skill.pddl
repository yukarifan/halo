(define (problem gemma4_multi_skill_showcase)
    ; Showcase multi-skill problem: flip block_r (o17 -> o2), rotate block_green (o1 -> o2),
    ; and build a 3-block oriented tower: block_r on block_green on block_red1.
    (:domain blocks-tamp)
    (:objects
        block_r - block_r_e
        block_red1 block_green block_blue - block
        workspace_table - table
        robot - gripper
    )
    (:init
        (on_table block_r workspace_table)
        (on_table block_red1 workspace_table)
        (on_table block_green workspace_table)
        (on_table block_blue workspace_table)
        (clear block_r)
        (clear block_red1)
        (clear block_green)
        (clear block_blue)
        (handempty robot)
        (gripper_at_init)
        (ori_of block_r o17)
        (ori_of block_red1 o1)
        (ori_of block_green o1)
        (ori_of block_blue o1)
    )
    (:goal (and
        (ori_of block_r o2)
        (ori_of block_green o2)
        (on block_green block_red1)
        (on block_r block_green)
    ))
    ;block_size_range = [0.04, 0.045]
    ;table_height_range = [0, 0.02]
)
