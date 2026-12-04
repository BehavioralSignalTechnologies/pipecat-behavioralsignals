from pipecat_behavioralsignals.turns import Turns


def test_with_no_turn_frames_each_final_ends_a_turn():
    turns = Turns()

    assert turns.final(1) == (0, 1)
    assert turns.final(2) == (1, 2)
    assert turns.final(2) == (1, 2)  # no new audio: the previous turn again


def test_two_late_finals_in_a_row_each_read_their_own_turn():
    turns = Turns()
    turns.started()
    turns.stopped(1)
    first = turns.final(1)
    turns.started()
    turns.stopped(2)

    assert first == (0, 1)
    assert turns.final(2) == (1, 2)


def test_a_turn_with_no_transcription_is_not_read_by_the_next_one():
    turns = Turns()
    turns.started()
    turns.stopped(1)
    turns.started()

    assert turns.final(2) == (1, 2)


def test_with_no_start_frames_a_turn_with_no_transcription_goes_to_the_next_final():
    turns = Turns()
    turns.stopped(1)
    first = turns.final(2)
    turns.stopped(2)
    second = turns.final(3)
    turns.stopped(3)

    assert first == (0, 2)
    assert second == (2, 3)
    assert turns.final(4) == (3, 4)


def test_a_late_second_final_reads_the_whole_turn():
    turns = Turns()
    turns.started()
    first = turns.final(1)
    turns.stopped(2)

    assert first == (0, 1)
    assert turns.final(2) == (0, 2)


def test_a_late_final_after_the_next_start_reads_the_new_turn():
    turns = Turns()
    turns.started()
    turns.stopped(1)
    turns.started()

    assert turns.final(1) == (1, 1)


def test_with_no_start_frames_a_final_before_the_stop_does_not_give_its_turn_to_the_next():
    turns = Turns()
    first = turns.final(1)
    turns.stopped(2)

    assert first == (0, 1)
    assert turns.final(3) == (2, 3)


def test_with_no_start_frames_a_late_second_final_reads_the_turn_that_ended():
    turns = Turns()
    turns.stopped(1)
    turns.final(2)
    turns.stopped(2)

    assert turns.final(2.05) == (1, 2)


def test_with_no_start_frames_a_late_final_does_not_count_as_a_read_of_the_next_turn():
    turns = Turns()
    turns.stopped(1)
    late = turns.final(1)
    turns.stopped(3)

    assert late == (0, 1)
    assert turns.final(3.5) == (1, 3.5)


def test_with_no_start_frames_an_on_time_final_is_the_read_of_its_turn():
    turns = Turns()
    first = turns.final(1)
    turns.stopped(1)

    assert first == (0, 1)
    assert turns.final(2) == (1, 2)


def test_with_no_start_frames_a_late_final_is_the_only_read_of_its_turn():
    turns = Turns()
    turns.stopped(1)
    late = turns.final(1)

    assert late == (0, 1)
    assert turns.final(2) == (1, 2)


def test_an_eager_transcription_reads_the_open_turn_so_far():
    turns = Turns()
    turns.started()
    turns.stopped(1)
    turns.started()

    assert turns.so_far(2) == (1, 2)


def test_an_eager_transcription_after_the_turn_end_reads_the_turn_that_ended():
    turns = Turns()
    turns.started()
    turns.stopped(1)

    assert turns.so_far(1.5) == (0, 1)


def test_an_eager_transcription_with_no_turn_frames_reads_since_the_last_final():
    turns = Turns()
    turns.final(1)

    assert turns.so_far(2) == (1, 2)
    assert turns.so_far(2) == (1, 2)  # it ends nothing
