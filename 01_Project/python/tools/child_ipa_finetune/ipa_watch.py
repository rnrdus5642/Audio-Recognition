"""Report IPA PER using the previously authorized conversation delivery."""
import base_watch as watch


def evaluation_text(data,previous=None):
    groups=data.get('groups',{})
    lines=['연령별 동일 비중 평균 IPA 음소 오류율(PER): '+watch.percent(data.get('macro_per'))]
    lines.append(' / '.join(f"{age}세 {watch.percent(groups.get(f'age:{age}',{}).get('per'))}" for age in range(3,7)))
    if previous and isinstance(previous.get('macro_per'),(float,int)):
        lines.append(f"직전 동일 검증셋 대비 PER 변화: {(data['macro_per']-previous['macro_per'])*100:+.2f}%p")
    lines.append('빈 출력이 아닌 비율: '+watch.percent(data.get('nonblank_fraction')))
    lines.append('PER는 IPA 음소 오류율이며 낮을수록 좋습니다. 기존 한글 CER이나 게임 정답률과 직접 비교하지 마세요.')
    return '\n'.join(lines)


def discover(run,progress):
    found=[];previous=None
    for path in sorted((run/'evaluations').glob('*.json'),key=lambda p:(p.stat().st_mtime_ns,p.name)):
        if path.name.endswith('.partial.json') or path.stem=='final-test':continue
        data=watch.read_json(path)
        if not data or data.get('status')!='complete':continue
        monitor=path.stem.startswith('monitor-')
        title='Huge IPA 직접 출력 · '+('중간 검증 완료' if monitor else '전체 개발 검증 완료')
        found.append(watch.report('evaluation',path,title,evaluation_text(data,previous if monitor else None),data['identity']))
        if monitor:previous=data
    path=run/'selection.json';data=watch.read_json(path)
    if data and data.get('selected'):
        selected=data['selected']
        body=f"선택 후보: {selected['label']}\n개발 검증 PER: {watch.percent(selected['macro_per'])}\n3세 PER: {watch.percent(selected['age3_per'])}"
        found.append(watch.report('selection',path,'Huge IPA 최종 평가 모델 선택',body,data))
    path=run/'result.json';data=watch.read_json(path)
    if data and data.get('status')=='complete':
        body=evaluation_text(data['test'])
        comparison=data['comparison']
        body+='\n동일 테스트셋 기존 Huge 자모→IPA PER: '+watch.percent(comparison['baseline_test']['macro_per'])
        body+=f"\n직접 IPA - 기존 방식: {comparison['test_macro_delta_pp']:+.2f}%p"
        body+='\n실제 게임 정답 판정은 별도 검증이 필요하며 배포 모델은 교체하지 않았습니다.'
        found.append(watch.report('complete',path,'Huge IPA 학습 및 비교 완료',body,data['model_sha256']))
    path=run/'failure.json';data=watch.read_json(path)
    if data:
        found.append(watch.report('failure',path,'Huge IPA 학습 오류',f"발생 시각: {data.get('at')}\n오류: {str(data.get('error'))[:1200]}",data))
    elif progress.get('status')=='needs_diagnosis':
        found.append(watch.report('diagnosis',run/'progress.json','Huge IPA 학습 점검 필요',
                     f"단계: {progress.get('stage')} / 업데이트: {progress.get('total_updates')}",
                     [progress.get('stage'),progress.get('total_updates'),progress.get('weights_id')]))
    return found


if __name__=='__main__':
    watch.discover=discover
    watch.main()
